#!/usr/bin/env python3
"""
Deepgram API Connection Test Script - Updated for SDK 4.0+

This script tests both TTS (Text-to-Speech) and STT (Speech-to-Text) functionality
with your Deepgram API key using the latest SDK.

Usage: python test_deepgram.py
"""

import os
import asyncio
import logging
from dotenv import load_dotenv
from deepgram import DeepgramClient, SpeakOptions, PrerecordedOptions
import io
import uuid

# Load environment variables
load_dotenv()

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Get API key
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")

def check_api_key():
    """Check if API key is configured"""
    if not DEEPGRAM_API_KEY:
        logger.error("❌ DEEPGRAM_API_KEY not found in environment variables!")
        logger.error("Please set your API key in your .env file:")
        logger.error("DEEPGRAM_API_KEY=your_api_key_here")
        return False
    
    logger.info(f"✅ Found API key ending in: ...{DEEPGRAM_API_KEY[-4:]}")
    return True

async def test_tts():
    """Test Text-to-Speech functionality"""
    logger.info("\n🎵 Testing Text-to-Speech (TTS)...")
    
    try:
        # Initialize client
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # Test parameters
        test_text = "Hello! This is a test of Deepgram's text to speech functionality."
        
        # CORRECTED: Configure TTS options for SDK 4.0+
        options = SpeakOptions(
            model="aura-asteria-en",
            encoding="mp3",
            # NOTE: Don't use sample_rate with mp3 encoding
            # NOTE: Don't use container parameter
        )
        
        logger.info(f"Generating speech for: '{test_text}'")
        
        # Create payload
        payload = {"text": test_text}
        
        # CORRECTED: Use stream_memory instead of deprecated stream
        response = await deepgram.speak.rest.v("1").stream_memory(
            source=payload,
            options=options
        )
        
        # Extract audio data
        audio_data = None
        if hasattr(response, 'stream'):
            if hasattr(response.stream, 'read'):
                if hasattr(response.stream, 'seek'):
                    response.stream.seek(0)
                audio_data = response.stream.read()
            elif hasattr(response.stream, 'getvalue'):
                audio_data = response.stream.getvalue()
            else:
                audio_data = response.stream
        elif hasattr(response, 'content'):
            audio_data = response.content
        elif isinstance(response, bytes):
            audio_data = response
        
        # Validate result
        if audio_data and len(audio_data) > 0:
            # Check if it looks like valid audio
            is_valid = (
                audio_data.startswith(b'ID3') or 
                audio_data.startswith(b'\xff\xfb') or 
                audio_data.startswith(b'\xff\xf3') or 
                audio_data.startswith(b'\xff\xf2') or
                audio_data.startswith(b'\xff\xe3') or
                (audio_data.startswith(b'RIFF') and b'WAVE' in audio_data[:20])
            )
            
            logger.info(f"✅ TTS Success! Generated {len(audio_data)} bytes of audio data")
            logger.info(f"   Audio format appears valid: {is_valid}")
            logger.info(f"   First 20 bytes: {audio_data[:20]}")
            
            # Optionally save test audio
            test_filename = f"test_tts_{uuid.uuid4().hex[:8]}.mp3"
            with open(test_filename, "wb") as f:
                f.write(audio_data)
            logger.info(f"   Saved test audio to: {test_filename}")
            
            return True
        else:
            logger.error("❌ TTS Failed: No audio data received")
            return False
            
    except Exception as e:
        logger.error(f"❌ TTS Error: {str(e)}")
        logger.error(f"   Error type: {type(e).__name__}")
        return False

async def test_stt():
    """Test Speech-to-Text functionality"""
    logger.info("\n🎤 Testing Speech-to-Text (STT)...")
    
    try:
        # Initialize client
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # First, we need audio data to transcribe
        # Let's create some using TTS, then transcribe it back
        logger.info("Step 1: Generating test audio with TTS...")
        
        test_text = "This is a test of speech to text functionality."
        
        # CORRECTED: TTS to create test audio with proper encoding
        tts_options = SpeakOptions(
            model="aura-asteria-en",
            encoding="linear16",  # Use linear16 for better STT compatibility
            # No sample_rate parameter needed
        )
        
        tts_payload = {"text": test_text}
        tts_response = await deepgram.speak.rest.v("1").stream_memory(
            source=tts_payload,
            options=tts_options
        )
        
        # Get audio data
        audio_data = None
        if hasattr(tts_response, 'stream'):
            if hasattr(tts_response.stream, 'read'):
                if hasattr(tts_response.stream, 'seek'):
                    tts_response.stream.seek(0)
                audio_data = tts_response.stream.read()
            else:
                audio_data = tts_response.stream
        elif hasattr(tts_response, 'content'):
            audio_data = tts_response.content
        
        if not audio_data:
            logger.error("❌ STT Test Failed: Could not generate test audio")
            return False
        
        logger.info(f"   Generated {len(audio_data)} bytes of test audio")
        
        # Step 2: Transcribe the audio
        logger.info("Step 2: Transcribing the audio...")
        
        # Configure STT options
        stt_options = PrerecordedOptions(
            model="nova-2",
            smart_format=True,
            language="en",
        )
        
        # Transcribe audio
        response = await deepgram.listen.prerecorded.v("1").transcribe_file(
            io.BytesIO(audio_data), 
            stt_options
        )
        
        # Extract transcription
        if (response.results and 
            response.results.channels and 
            len(response.results.channels) > 0 and
            response.results.channels[0].alternatives and
            len(response.results.channels[0].alternatives) > 0):
            
            transcription = response.results.channels[0].alternatives[0].transcript
            logger.info(f"✅ STT Success!")
            logger.info(f"   Original text: '{test_text}'")
            logger.info(f"   Transcribed:   '{transcription}'")
            
            # Check similarity
            original_words = set(test_text.lower().split())
            transcribed_words = set(transcription.lower().split())
            similarity = len(original_words.intersection(transcribed_words)) / len(original_words) if original_words else 0
            
            logger.info(f"   Word similarity: {similarity:.1%}")
            
            return True
        else:
            logger.error("❌ STT Failed: No transcription received")
            return False
            
    except Exception as e:
        logger.error(f"❌ STT Error: {str(e)}")
        logger.error(f"   Error type: {type(e).__name__}")
        return False

async def test_available_models():
    """Test available models with correct parameters"""
    logger.info("\n📋 Checking available models...")
    
    try:
        deepgram = DeepgramClient(DEEPGRAM_API_KEY)
        
        # Test different TTS models with minimal parameters
        test_models = [
            "aura-asteria-en",
            "aura-luna-en", 
            "aura-orpheus-en"
        ]
        
        logger.info("Testing TTS models:")
        for model in test_models:
            try:
                # Use minimal options that should work
                options = SpeakOptions(
                    model=model,
                    encoding="mp3",
                    # No other parameters to avoid conflicts
                )
                
                payload = {"text": "Test"}
                response = await deepgram.speak.rest.v("1").stream_memory(
                    source=payload,
                    options=options
                )
                
                # Just check if we get any response
                audio_data = None
                if hasattr(response, 'stream') and hasattr(response.stream, 'read'):
                    audio_data = response.stream.read()
                elif hasattr(response, 'content'):
                    audio_data = response.content
                elif isinstance(response, bytes):
                    audio_data = response
                
                if audio_data and len(audio_data) > 0:
                    logger.info(f"   ✅ {model}: Working ({len(audio_data)} bytes)")
                else:
                    logger.info(f"   ❌ {model}: No audio data")
                    
            except Exception as e:
                logger.info(f"   ❌ {model}: Error - {str(e)}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model test error: {str(e)}")
        return False

async def main():
    """Main test function"""
    logger.info("🚀 Starting Deepgram API Connection Tests (SDK 4.0+)")
    logger.info("=" * 60)
    
    # Check API key
    if not check_api_key():
        return
    
    # Run tests
    results = {
        "tts": await test_tts(),
        "stt": await test_stt(),
        "models": await test_available_models()
    }
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("📊 TEST SUMMARY")
    logger.info("=" * 60)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{test_name.upper()}: {status}")
    
    all_passed = all(results.values())
    if all_passed:
        logger.info("\n🎉 All tests passed! Deepgram API is working correctly.")
    else:
        logger.info("\n⚠️  Some tests failed. Check the errors above.")
        logger.info("Common issues:")
        logger.info("- Invalid API key or expired credits")
        logger.info("- Using deprecated SDK methods")
        logger.info("- Incorrect parameter combinations")
        logger.info("- Network connectivity issues")

if __name__ == "__main__":
    asyncio.run(main())