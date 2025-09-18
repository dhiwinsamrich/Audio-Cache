import os
import asyncio
from deepgram import DeepgramClient, PrerecordedOptions
from dotenv import load_dotenv
import logging
import io

load_dotenv()

logger = logging.getLogger(__name__)

# Initialize the Deepgram client
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
logger.info(f"Deepgram API Key loaded (last 4 chars): {DEEPGRAM_API_KEY[-4:] if DEEPGRAM_API_KEY else 'Not set'}")


async def _transcribe_audio_async(audio_data: bytes) -> str:
    """
    Transcribe audio using Deepgram's STT API asynchronously.
    """
    try:
        # If no API key is provided, return dummy text
        if not DEEPGRAM_API_KEY:
            logger.warning("--- No Deepgram API key found. Returning dummy transcription ---")
            return "This is a dummy transcription because no Deepgram API key was provided."
            
        # Initialize the Deepgram client
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # Set up STT options
        options = PrerecordedOptions(
            model="nova-2",
            smart_format=True,
            language="en",
            detect_language=True
        )
        
        # Send the audio to Deepgram for transcription
        response = await deepgram.listen.prerecorded.v("1").transcribe_file(io.BytesIO(audio_data), options)
        
        # Extract the transcription from the response
        transcript = response.results.channels[0].alternatives[0].transcript
        
        logger.info(f"--- Transcribed audio with Deepgram: '{transcript}' ---")
        return transcript
        
    except Exception as e:
        logger.error(f"Error transcribing audio with Deepgram: {str(e)}")
        # Return dummy text as fallback
        return "Error transcribing audio. Please try again."

def transcribe_audio(audio_data: bytes) -> str:
    """
    Transcribe audio using Deepgram's STT API.
    
    Args:
        audio_data: The audio data as bytes
        
    Returns:
        The transcribed text
    """
    # Run the async function in a new event loop
    return asyncio.run(_transcribe_audio_async(audio_data))