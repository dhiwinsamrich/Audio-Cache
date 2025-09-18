from fastapi import FastAPI, HTTPException, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import os
import uvicorn

from services.llm_service import get_emotional_response
from services.cache_manager import get_cache_key, check_cache, save_to_cache, check_semantic_cache, save_to_vector_cache, save_voice_to_redis, CACHE_DIR
from services.tts_service import generate_speech
from services.stt_service import transcribe_audio
from services.voice_bot import VoiceBot
import asyncio
import json
import time
import logging

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from utils.logger_config import setup_logging

# Setup logging as early as possible
setup_logging()

logger = logging.getLogger(__name__)

app = FastAPI()

# Create a templates directory
os.makedirs("templates", exist_ok=True)

# Create a static directory for JS, CSS, etc.
os.makedirs("static", exist_ok=True)

# Mount the static directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up Jinja2 templates
templates = Jinja2Templates(directory="templates")

class PromptRequest(BaseModel):
    prompt: str
    use_semantic_cache: bool = True  # Whether to use semantic caching
    similarity_threshold: float = 0.9  # Threshold for semantic similarity

@app.get("/", response_class=HTMLResponse)
async def get_root():
    return RedirectResponse(url="/voice")

@app.get("/upload")
async def get_upload_page(request: Request):
    """
    Endpoint to serve the audio upload page for STT functionality.
    """
    return templates.TemplateResponse("upload_audio.html", {"request": request})

@app.post("/upload-audio")
async def upload_audio(audio_file: UploadFile = File(...)):
    """
    Endpoint for speech-to-text functionality using Deepgram.
    """
    try:
        # Read the audio file
        audio_data = await audio_file.read()
        
        # Transcribe the audio using Deepgram
        transcription = transcribe_audio(audio_data)
        
        # Return the transcription
        return JSONResponse(content={"transcription": transcription})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

# Voice bot instance
voice_bot = None
voice_bot_events = []

@app.get("/voice")
async def voice_bot_page(request: Request):
    return templates.TemplateResponse("voice_bot.html", {"request": request})

@app.post("/start-voice-bot")
async def start_voice_bot():
    """Start the voice bot"""
    global voice_bot
    
    try:
        if voice_bot and voice_bot.is_listening:
            return {"success": False, "error": "Voice bot is already running"}
        
        # Create a new voice bot instance
        voice_bot = VoiceBot(response_callback=voice_bot_callback)
        voice_bot.start_listening()
        
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/stop-voice-bot")
async def stop_voice_bot():
    """Stop the voice bot"""
    global voice_bot
    
    try:
        if not voice_bot or not voice_bot.is_listening:
            return {"success": False, "error": "Voice bot is not running"}
        
        voice_bot.stop_listening()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/speak-test")
async def speak_test(text: str = Form(...), emotion: str = Form("Neutral")):
    logging.info(f"Received /speak-test request for text: {text}, emotion: {emotion}")
    start_time = time.time()
    
    # Generate a unique cache key based on text and emotion
    cache_key = get_cache_key(text, emotion)
    logging.info(f"Generated cache key: {cache_key}")

    audio_file_path = None
    voice_id = None
    cache_hit_type = "none"
    audio_data = None

    # 1. Check exact match cache
    exact_match_audio_path = check_cache(cache_key)
    if exact_match_audio_path:
        audio_file_path = exact_match_audio_path
        cache_hit_type = "exact"
        logging.info(f"Exact cache hit for key: {cache_key}")
        # Read audio data from file
        with open(audio_file_path, "rb") as f:
            audio_data = f.read()
    else:
        # 2. Check semantic cache if no exact match
        logging.info(f"No exact cache hit for {cache_key}. Checking semantic cache...")
        audio_file_path, voice_id = check_semantic_cache(text, emotion, 0.9)
        if audio_file_path:
            cache_hit_type = "semantic"
            logging.info(f"Semantic cache hit for text: {text}, emotion: {emotion}. Found audio: {audio_file_path}")
            # Read audio data from file
            with open(audio_file_path, "rb") as f:
                audio_data = f.read()
        else:
            # 3. Generate new speech if no cache hit
            logging.info(f"No semantic cache hit for {text}, emotion: {emotion}. Generating new speech...")
            try:
                # Use await since generate_speech is async
                audio_data, voice_id = await generate_speech(text, emotion)
                if audio_data and voice_id:
                    # Save audio data to file cache
                    audio_file_path = save_to_cache(cache_key, audio_data)
                    
                    # Save voice data to Redis
                    save_voice_to_redis(voice_id, audio_data)
                    
                    # Save to vector cache
                    save_to_vector_cache(text, emotion, voice_id, audio_file_path)
                    
                    cache_hit_type = "generated"
                    logging.info(f"Generated new speech and saved to cache: {audio_file_path}")
                else:
                    logging.error(f"Speech generation failed or returned no audio/voice_id for text: {text}, emotion: {emotion}")
                    return JSONResponse({
                        "success": False,
                        "error": "Speech generation failed."
                    }, status_code=500)
            except Exception as e:
                logging.error(f"Error during speech generation for text: {text}, emotion: {emotion}: {e}")
                return JSONResponse({
                    "success": False,
                    "error": f"Speech generation failed: {e}"
                }, status_code=500)

    end_time = time.time()
    duration = end_time - start_time
    logging.info(f"Speech generation/retrieval for '{text}' took {duration:.2f} seconds. Cache hit type: {cache_hit_type}")

    if audio_data and len(audio_data) > 0:
        # Convert audio file to base64 for JSON response
        import base64
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        
        return JSONResponse({
            "success": True,
            "text": text,
            "emotion": emotion,
            "status": cache_hit_type,
            "audio_base64": audio_base64,
            "audio_length": len(audio_data),
            "voice_id": voice_id,
            "audio_type": "audio/mpeg"
        })
    else:
        logging.error(f"No audio data available after processing: {audio_file_path}")
        return JSONResponse({
            "success": False,
            "error": "No audio data available."
        }, status_code=404)

@app.post("/conversation")
async def conversation(request: PromptRequest):
    """
    Endpoint for conversation with the LLM (without TTS).
    This returns just the text response and emotion.
    """
    logging.info(f"Received conversation request: {request.prompt}")
    
    try:
        # Get emotional response from LLM
        response_data = get_emotional_response(request.prompt)
        response_text = response_data.get("response_text", "")
        emotion = response_data.get("emotion", "Neutral")
        
        if not response_text:
            return JSONResponse({
                "success": False,
                "error": "No response generated from LLM"
            }, status_code=500)
        
        return JSONResponse({
            "success": True,
            "response_text": response_text,
            "emotion": emotion,
            "status": "llm_generated"
        })
        
    except Exception as e:
        logging.error(f"Error in conversation endpoint: {e}")
        return JSONResponse({
            "success": False,
            "error": f"Conversation failed: {e}"
        }, status_code=500)

@app.get("/tts-test")
async def tts_test_page(request: Request):
    """
    Endpoint to serve the TTS test page.
    """
    return templates.TemplateResponse("tts_test.html", {"request": request})

@app.post("/manual-command")
async def manual_command(command: str = Form(...), text: str = Form(...), emotion: str = Form("Neutral")):
    logging.info(f"Received /manual-command request: Command='{command}', Text='{text}', Emotion='{emotion}'")
    start_time = time.time()

    audio_file_path = None
    voice_id = None
    cache_hit_type = "none"
    audio_data = None

    if command == "speak":
        similarity_threshold = 0.9
        cache_key = get_cache_key(text, emotion)
        exact_match_audio_path = check_cache(cache_key)

        if exact_match_audio_path:
            audio_file_path = exact_match_audio_path
            cache_hit_type = "exact"
            logging.info(f"Exact cache hit for key: {cache_key}")
            # Read audio data from file
            with open(audio_file_path, "rb") as f:
                audio_data = f.read()
        else:
            logging.info(f"No exact cache hit for {cache_key}. Checking semantic cache...")
            audio_file_path, voice_id = check_semantic_cache(text, emotion, similarity_threshold)
            if audio_file_path:
                cache_hit_type = "semantic"
                logging.info(f"Semantic cache hit for text: {text}, emotion: {emotion}. Found audio: {audio_file_path}")
                # Read audio data from file
                with open(audio_file_path, "rb") as f:
                    audio_data = f.read()
            else:
                logging.info(f"No semantic cache hit for {text}, emotion: {emotion}. Generating new speech...")
                try:
                    # Use await since generate_speech is async
                    audio_data, voice_id = await generate_speech(text, emotion)
                    if audio_data and voice_id:
                        # Save audio data to file cache
                        audio_file_path = save_to_cache(cache_key, audio_data)
                        
                        # Save voice data to Redis
                        save_voice_to_redis(voice_id, audio_data)
                        
                        # Save to vector cache
                        save_to_vector_cache(text, emotion, voice_id, audio_file_path)
                        
                        cache_hit_type = "generated"
                        logging.info(f"Generated new speech and saved to cache: {audio_file_path}")
                    else:
                        logging.error(f"Speech generation failed or returned no audio/voice_id for text: {text}, emotion: {emotion}")
                        raise HTTPException(status_code=500, detail="Speech generation failed.")
                except Exception as e:
                    logging.error(f"Error during speech generation for text: {text}, emotion: {emotion}: {e}")
                    raise HTTPException(status_code=500, detail=f"Speech generation failed: {e}")

        end_time = time.time()
        duration = end_time - start_time
        logging.info(f"Manual 'speak' command for '{text}' took {duration:.2f} seconds. Cache hit type: {cache_hit_type}")

        if audio_data and len(audio_data) > 0:
            # Convert audio file to base64 for JSON response
            import base64
            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
            
            return JSONResponse({
                "success": True,
                "response_text": text,
                "emotion": emotion,
                "status": cache_hit_type,
                "audio_base64": audio_base64,
                "audio_length": len(audio_data),
                "voice_id": voice_id,
                "audio_type": "audio/mpeg"
            })
        else:
            logging.error(f"No audio data available after processing: {audio_file_path}")
            return JSONResponse({
                "success": False,
                "error": "No audio data available."
            }, status_code=404)
    else:
        return JSONResponse({
            "success": False,
            "error": "Invalid command."
        }, status_code=400)

@app.get("/voice-bot-events")
async def voice_bot_events_endpoint():
    """SSE endpoint for voice bot events"""
    async def event_generator():
        global voice_bot_events
        last_event_index = 0
        
        while True:
            # Check for new events
            if last_event_index < len(voice_bot_events):
                # Get new events
                new_events = voice_bot_events[last_event_index:]
                last_event_index = len(voice_bot_events)
                
                # Send events
                for event in new_events:
                    yield f"data: {json.dumps(event)}\n\n"
            
            # Wait before checking again
            await asyncio.sleep(0.5)
    
    return StreamingResponse(event_generator(), media_type="text/event-stream")

def voice_bot_callback(data):
    """Callback function for voice bot events"""
    global voice_bot_events
    voice_bot_events.append(data)