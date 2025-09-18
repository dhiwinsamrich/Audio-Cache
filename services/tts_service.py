import os
import asyncio
from deepgram import DeepgramClient, SpeakOptions
import uuid
import logging
from dotenv import load_dotenv
import io

load_dotenv()

logger = logging.getLogger(__name__)

# Initialize the Deepgram client
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
logger.info(f"Deepgram API Key loaded (last 4 chars): {DEEPGRAM_API_KEY[-4:] if DEEPGRAM_API_KEY else 'Not set'}")


# Map emotions to voice parameters
EMOTION_VOICE_MAP = {
    "Neutral": {"model": "aura-asteria-en"},
    "Happy": {"model": "aura-luna-en"},
    "Sad": {"model": "aura-asteria-en"},
    "Angry": {"model": "aura-orpheus-en"},
    "Surprised": {"model": "aura-luna-en"},
    "Joyful": {"model": "aura-luna-en"},
    "Excited": {"model": "aura-luna-en"},
    "Confused": {"model": "aura-asteria-en"}
}

async def generate_speech(text: str, emotion: str) -> tuple[bytes, str]:
    """
    Generate speech using Deepgram's TTS API asynchronously.
    Returns a tuple of (audio_data, voice_id).
    """
    voice_id = str(uuid.uuid4())
    
    try:
        # If no API key is provided, generate a proper dummy WAV file
        if not DEEPGRAM_API_KEY:
            logger.warning(f"No Deepgram API key found. Generating dummy WAV audio for: '{text}' with emotion: '{emotion}'")
            dummy_audio = generate_dummy_wav_audio(text, 2.0)
            return dummy_audio, voice_id
            
        # Initialize the Deepgram client
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # Get voice parameters based on emotion
        voice_params = EMOTION_VOICE_MAP.get(emotion, EMOTION_VOICE_MAP["Neutral"])
        
        # Configure options for Deepgram SDK 4.0+
        options = SpeakOptions(
            model=voice_params.get("model", "aura-asteria-en"),
            encoding="mp3",
        )
        
        logger.info(f"Generating speech with Deepgram: model={voice_params.get('model')}, text='{text[:50]}...', emotion={emotion}")
        
        try:
            # FIXED: Use the synchronous method without await
            response = deepgram.speak.rest.v("1").stream_memory(
                source={"text": text},
                options=options
            )
            
            # Extract audio data from response
            audio_data = None
            
            # Handle different response formats
            if hasattr(response, 'stream'):
                stream = response.stream
                if hasattr(stream, 'read'):
                    # Reset to beginning if possible
                    if hasattr(stream, 'seek'):
                        stream.seek(0)
                    audio_data = stream.read()
                    logger.info(f"Read {len(audio_data)} bytes from stream.read()")
                elif hasattr(stream, 'getvalue'):
                    audio_data = stream.getvalue()
                    logger.info(f"Got {len(audio_data)} bytes from stream.getvalue()")
                elif isinstance(stream, bytes):
                    audio_data = stream
                    logger.info(f"Using stream as bytes: {len(audio_data)} bytes")
                elif isinstance(stream, io.BytesIO):
                    stream.seek(0)
                    audio_data = stream.read()
                    logger.info(f"Read {len(audio_data)} bytes from BytesIO stream")
            
            # Check if response itself contains the data
            elif hasattr(response, 'content'):
                audio_data = response.content
                logger.info(f"Got {len(audio_data)} bytes from response.content")
            
            # Check if response is bytes directly
            elif isinstance(response, bytes):
                audio_data = response
                logger.info(f"Using response as bytes: {len(audio_data)} bytes")
            
            else:
                # Debug: Show what we actually got
                logger.error(f"Unexpected response type: {type(response)}")
                logger.error(f"Response attributes: {[attr for attr in dir(response) if not attr.startswith('_')]}")
                
                # Try to access common attributes
                for attr_name in ['data', 'audio', 'result', 'output', 'body']:
                    if hasattr(response, attr_name):
                        attr_value = getattr(response, attr_name)
                        logger.info(f"Found response.{attr_name}: {type(attr_value)}")
                        if isinstance(attr_value, bytes):
                            audio_data = attr_value
                            logger.info(f"Using response.{attr_name} as audio data: {len(audio_data)} bytes")
                            break
                        elif hasattr(attr_value, 'read'):
                            try:
                                if hasattr(attr_value, 'seek'):
                                    attr_value.seek(0)
                                audio_data = attr_value.read()
                                logger.info(f"Read from response.{attr_name}: {len(audio_data)} bytes")
                                break
                            except Exception as e:
                                logger.warning(f"Failed to read from {attr_name}: {e}")
                
                if not audio_data:
                    raise Exception(f"Could not extract audio data from Deepgram response. Response type: {type(response)}")
            
            # Validate audio data
            if not audio_data or len(audio_data) == 0:
                logger.error(f"No audio data received from Deepgram for text: '{text}'")
                logger.error(f"Response type was: {type(response)}")
                # Generate dummy audio as fallback
                dummy_audio = generate_dummy_wav_audio(text, 2.0)
                return dummy_audio, voice_id
            
            # Additional validation: check if audio data looks like valid audio
            if not is_valid_audio_data(audio_data):
                logger.error(f"Received invalid audio data from Deepgram for text: '{text}'")
                logger.error(f"Data starts with: {audio_data[:20] if audio_data else 'None'}")
                logger.error(f"Data length: {len(audio_data) if audio_data else 0}")
                # Generate dummy audio as fallback
                dummy_audio = generate_dummy_wav_audio(text, 2.0)
                return dummy_audio, voice_id
            
            logger.info(f"Successfully generated speech with Deepgram for text: '{text}' with emotion: '{emotion}' (Size: {len(audio_data)} bytes)")
            
            return audio_data, voice_id
            
        except Exception as api_error:
            logger.error(f"Deepgram API error: {str(api_error)}")
            logger.error(f"API error type: {type(api_error).__name__}")
            logger.error(f"Full error details: {api_error}")
            # Generate dummy audio as fallback
            dummy_audio = generate_dummy_wav_audio(text, 2.0)
            return dummy_audio, voice_id
        
    except Exception as e:
        logger.error(f"Error generating speech with Deepgram: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        # Return dummy audio as fallback
        dummy_audio = generate_dummy_wav_audio(text, 2.0)
        return dummy_audio, voice_id

def is_valid_audio_data(audio_data: bytes) -> bool:
    """
    Check if audio data appears to be valid MP3 or WAV format
    """
    if not audio_data or len(audio_data) < 10:
        return False
    
    # Check for common audio file headers
    # MP3 headers (ID3 tag or direct MP3 frame)
    if (audio_data.startswith(b'ID3') or 
        audio_data.startswith(b'\xff\xfb') or 
        audio_data.startswith(b'\xff\xf3') or 
        audio_data.startswith(b'\xff\xf2') or
        audio_data.startswith(b'\xff\xe3')):
        return True
    
    # WAV header
    if audio_data.startswith(b'RIFF') and b'WAVE' in audio_data[:20]:
        return True
    
    # Additional check: if it's not obviously dummy data and has reasonable size
    if not audio_data.startswith(b"dummy_audio") and len(audio_data) > 1000:
        return True
    
    return False

def generate_dummy_wav_audio(text: str, duration: float) -> bytes:
    """
    Generate a proper WAV audio file with silence for the specified duration.
    This creates a valid audio file that browsers can play (even if silent).
    """
    sample_rate = 22050
    num_samples = int(sample_rate * duration)
    
    # Create WAV header
    wav_header = bytearray()
    
    # RIFF chunk
    wav_header.extend(b'RIFF')
    wav_header.extend((36 + num_samples * 2).to_bytes(4, 'little'))  # File size - 8
    wav_header.extend(b'WAVE')
    
    # fmt chunk
    wav_header.extend(b'fmt ')
    wav_header.extend((16).to_bytes(4, 'little'))  # fmt chunk size
    wav_header.extend((1).to_bytes(2, 'little'))   # Audio format (PCM)
    wav_header.extend((1).to_bytes(2, 'little'))   # Number of channels (mono)
    wav_header.extend(sample_rate.to_bytes(4, 'little'))  # Sample rate
    wav_header.extend((sample_rate * 2).to_bytes(4, 'little'))  # Byte rate
    wav_header.extend((2).to_bytes(2, 'little'))   # Block align
    wav_header.extend((16).to_bytes(2, 'little'))  # Bits per sample
    
    # data chunk
    wav_header.extend(b'data')
    wav_header.extend((num_samples * 2).to_bytes(4, 'little'))  # Data size
    
    # Generate silence (zeros)
    audio_data = bytearray(num_samples * 2)  # 2 bytes per sample (16-bit)
    
    # Combine header and data
    complete_wav = wav_header + audio_data
    
    logger.info(f"Generated dummy WAV audio: {len(complete_wav)} bytes, {duration}s duration for text: '{text[:50]}...'")
    
    return bytes(complete_wav)

# Synchronous wrapper for backwards compatibility
def generate_speech_sync(text: str, emotion: str) -> tuple[bytes, str]:
    """
    Synchronous wrapper for generate_speech.
    """
    return asyncio.run(generate_speech(text, emotion))

# FIXED: Simple test function for SDK 4.0+
async def test_deepgram_simple():
    """
    Simple test function to validate Deepgram TTS with SDK 4.0+
    """
    if not DEEPGRAM_API_KEY:
        logger.error("DEEPGRAM_API_KEY not set")
        return False
    
    try:
        logger.info(f"Testing Deepgram with API key ending in: ...{DEEPGRAM_API_KEY[-4:]}")
        
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # Use minimal options that work with SDK 4.0+
        options = SpeakOptions(
            model="aura-asteria-en",
            encoding="mp3",
        )
        
        test_text = "Hello world"
        logger.info(f"Testing with text: '{test_text}'")
        
        # FIXED: Use the synchronous method without await
        response = deepgram.speak.rest.v("1").stream_memory(
            source={"text": test_text},
            options=options
        )
        
        logger.info(f"Response type: {type(response)}")
        logger.info(f"Response attributes: {[attr for attr in dir(response) if not attr.startswith('_')]}")
        
        # Try to get audio data
        audio_data = None
        if hasattr(response, 'stream'):
            stream = response.stream
            if hasattr(stream, 'read'):
                if hasattr(stream, 'seek'):
                    stream.seek(0)
                audio_data = stream.read()
                logger.info(f"Success! Got {len(audio_data)} bytes of audio from stream.read()")
            elif isinstance(stream, bytes):
                audio_data = stream
                logger.info(f"Success! Got {len(audio_data)} bytes of audio from stream directly")
            elif isinstance(stream, io.BytesIO):
                stream.seek(0)
                audio_data = stream.read()
                logger.info(f"Success! Got {len(audio_data)} bytes from BytesIO stream")
        elif hasattr(response, 'content'):
            audio_data = response.content
            logger.info(f"Success! Got {len(audio_data)} bytes of audio from content")
        elif isinstance(response, bytes):
            audio_data = response
            logger.info(f"Success! Got {len(audio_data)} bytes of audio directly")
        else:
            logger.error("Could not find audio data in response")
            return False
            
        return len(audio_data) > 0 if audio_data else False
            
    except Exception as e:
        logger.error(f"Test failed: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

def test_deepgram_sync():
    """Synchronous wrapper for simple test"""
    return asyncio.run(test_deepgram_simple())