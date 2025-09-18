import os
import time
import threading
import speech_recognition as sr
from typing import Callable, Optional, Dict, Any
import io
import logging
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor

from services.llm_service import get_emotional_response
from services.tts_service import generate_speech
from services.stt_service import transcribe_audio

logger = logging.getLogger(__name__)

class VoiceBot:
    """
    Voice bot for continuous speech recognition and response
    """
    
    def __init__(self, 
                 response_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
                 language: str = "en-US"):
        """
        Initialize the voice bot
        
        Args:
            response_callback: Optional callback function for responses
            language: The language for speech recognition (default: "en-US")
        """
        self.response_callback = response_callback
        self.language = language
        
        # Initialize speech recognizer
        self.recognizer = sr.Recognizer()
        
        # Adjust for ambient noise - more conservative settings
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.energy_threshold = 1000  # Lower threshold for better sensitivity
        self.recognizer.pause_threshold = 1.0  # Wait 1 second of silence before processing
        self.recognizer.phrase_threshold = 0.3  # Minimum audio before considering it a phrase
        self.recognizer.non_speaking_duration = 0.8  # How long to wait before considering speech ended
        
        # State variables
        self.is_listening = False
        self.is_processing = False
        self.listen_thread = None
        self.microphone = None
        
        # Thread pool for processing commands
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # Rate limiting to prevent multiple simultaneous processing
        self.last_process_time = 0
        self.min_process_interval = 2.0  # Minimum 2 seconds between processing commands
    
    def start_listening(self):
        """
        Start listening for voice commands in a separate thread
        """
        if self.is_listening:
            logger.info("Already listening")
            return
        
        self.is_listening = True
        self.listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listen_thread.start()
        logger.info("Voice bot started. Always listening.")
    
    def stop_listening(self):
        """
        Stop listening for voice commands
        """
        self.is_listening = False
        if self.listen_thread:
            self.listen_thread.join(timeout=5)
            self.listen_thread = None
        
        # Shutdown executor
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)
        
        logger.info("Voice bot stopped")
    
    def _listen_loop(self):
        """
        Main listening loop with improved error handling and stability
        """
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        try:
            # Initialize microphone once
            self.microphone = sr.Microphone()
            logger.info("Microphone initialized")
            
            # Initial ambient noise adjustment
            with self.microphone as source:
                logger.info("Adjusting for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(source, duration=2)
                logger.info(f"Energy threshold set to: {self.recognizer.energy_threshold}")
            
        except Exception as e:
            logger.error(f"Failed to initialize microphone: {e}")
            return
        
        while self.is_listening:
            try:
                # Check if we should process (rate limiting)
                current_time = time.time()
                if self.is_processing or (current_time - self.last_process_time < self.min_process_interval):
                    time.sleep(0.1)
                    continue
                
                with self.microphone as source:
                    logger.debug("Listening for speech...")
                    
                    # Listen with timeout to prevent hanging
                    try:
                        audio = self.recognizer.listen(
                            source, 
                            timeout=1,  # Timeout after 1 second if no speech detected
                            phrase_time_limit=10  # Maximum 10 seconds per phrase
                        )
                        
                        # Reset error counter on successful audio capture
                        consecutive_errors = 0
                        
                        # Process the audio in background
                        self._process_audio_async(audio)
                        
                    except sr.WaitTimeoutError:
                        # This is normal - just means no speech was detected
                        continue
                        
            except sr.UnknownValueError:
                logger.debug("Speech was unintelligible")
                consecutive_errors += 1
                
            except sr.RequestError as e:
                logger.error(f"Speech recognition service error: {e}")
                consecutive_errors += 1
                time.sleep(1)  # Wait before retrying
                
            except Exception as e:
                logger.error(f"Unexpected error in listen loop: {e}")
                consecutive_errors += 1
                time.sleep(0.5)
            
            # If too many consecutive errors, take a longer break
            if consecutive_errors >= max_consecutive_errors:
                logger.warning(f"Too many consecutive errors ({consecutive_errors}). Taking a break...")
                time.sleep(5)
                consecutive_errors = 0
                
                # Try to reinitialize microphone
                try:
                    self.microphone = sr.Microphone()
                    with self.microphone as source:
                        self.recognizer.adjust_for_ambient_noise(source, duration=1)
                    logger.info("Microphone reinitialized")
                except Exception as e:
                    logger.error(f"Failed to reinitialize microphone: {e}")
    
    def _process_audio_async(self, audio):
        """
        Process audio in a separate thread to avoid blocking the listen loop
        """
        if self.is_processing:
            logger.debug("Already processing audio, skipping")
            return
        
        # Submit processing task to thread pool
        future = self.executor.submit(self._process_audio, audio)
    
    def _process_audio(self, audio):
        """
        Process the captured audio
        """
        if self.is_processing:
            return
        
        self.is_processing = True
        self.last_process_time = time.time()
        
        try:
            # Convert audio to WAV format for Deepgram
            wav_data = self._convert_audio_to_wav(audio)
            
            # Use Deepgram for command transcription
            command = transcribe_audio(wav_data)
            logger.info(f"Transcribed command: '{command}'")
            
            # Process command if not empty and meaningful
            if command and len(command.strip()) > 3:  # Minimum 3 characters to be meaningful
                # Check if it's not just noise/filler words
                filler_words = {'um', 'uh', 'hmm', 'ah', 'er', 'the', 'a', 'an'}
                words = command.lower().strip().split()
                meaningful_words = [w for w in words if w not in filler_words]
                
                if meaningful_words:
                    logger.info(f"Processing meaningful command: {command}")
                    # Run async processing
                    self._run_async_processing(command)
                else:
                    logger.debug(f"Ignoring filler words: {command}")
            else:
                logger.debug(f"Ignoring short/empty command: '{command}'")
                
        except Exception as e:
            logger.error(f"Error processing audio: {e}")
        finally:
            # Add a small delay before allowing next processing
            time.sleep(1)
            self.is_processing = False

    def _run_async_processing(self, command: str):
        """Run async command processing in a new event loop"""
        try:
            # Create a new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                # Run the async processing and get the result
                result = loop.run_until_complete(self._process_command_async(command))
                
                # Call the response callback with the result
                if self.response_callback and result:
                    self.response_callback(result)
            finally:
                loop.close()
                
        except Exception as e:
            logger.error(f"Error in async processing: {e}")

    async def _process_command_async(self, command: str):
        """Process the transcribed command asynchronously"""
        try:
            logger.info(f"Getting LLM response for: {command}")
            response_data = get_emotional_response(command)
            response_text = response_data.get("response_text", "")
            emotion = response_data.get("emotion", "Neutral")
            
            if not response_text:
                logger.warning("No response text generated from LLM")
                return None
            
            logger.info(f"LLM response: '{response_text}' (emotion: {emotion})")
            
            # Generate speech
            logger.info(f"Generating speech for response...")
            audio_response, voice_id = await generate_speech(response_text, emotion)
            
            audio_base64 = None
            if audio_response and len(audio_response) > 0:
                # Validate audio data before encoding
                logger.info(f"Raw audio data size: {len(audio_response)} bytes")
                
                # Check if audio data looks valid (not just dummy data)
                if audio_response.startswith(b"dummy_audio"):
                    logger.warning("Received dummy audio data - TTS may not be working properly")
                    audio_base64 = None
                else:
                    audio_base64 = base64.b64encode(audio_response).decode('utf-8')
                    logger.info(f"Generated valid speech audio, base64 length: {len(audio_base64)}")
            else:
                logger.warning("No audio generated from TTS or empty audio data")

            return {
                "text": response_text, 
                "audio": audio_base64,
                "emotion": emotion, 
                "voice_id": voice_id,
                "audio_length": len(audio_response) if audio_response else 0
            }
            
        except Exception as e:
            logger.error(f"Error in command processing: {e}")
            return None

    def _convert_audio_to_wav(self, audio_data: sr.AudioData) -> bytes:
        """
        Convert AudioData to WAV format.
        """
        try:
            return audio_data.get_wav_data()
        except Exception as e:
            logger.error(f"Error converting audio to WAV: {e}")
            raise

    def process_manual_command(self, command: str) -> Dict[str, Any]:
        """
        Synchronous wrapper for manual command processing.
        """
        try:
            # Create new event loop for this synchronous call
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(self.process_manual_command_async(command))
            finally:
                loop.close()
        except Exception as e:
            logger.error(f"Error in manual command processing: {e}")
            return {"error": str(e)}

    async def process_manual_command_async(self, command: str) -> Dict[str, Any]:
        """
        Process a command manually (e.g., from a text input) asynchronously.
        """
        try:
            logger.info(f"Processing manual command: {command}")
            response_data = get_emotional_response(command)
            response_text = response_data.get("response_text", "")
            emotion = response_data.get("emotion", "Neutral")

            audio_base64 = None
            voice_id = None
            
            if response_text:
                logger.info(f"Generating speech for manual response: {response_text} with emotion: {emotion}")
                audio_response, voice_id = await generate_speech(response_text, emotion)
                if audio_response:
                    audio_base64 = base64.b64encode(audio_response).decode('utf-8')
            else:
                logger.warning("No response text generated for manual command")

            return {
                "text": response_text, 
                "audio": audio_base64,  # Changed from audio_base64 to audio for consistency
                "emotion": emotion, 
                "voice_id": voice_id
            }
            
        except Exception as e:
            logger.error(f"Error processing manual command: {e}")
            return {"error": str(e)}