# Conversational AI with Vector DB and Deepgram

This project implements a conversational AI system with the following features:

- Emotional responses using Google's Gemini API
- Vector database (Chroma DB) for semantic caching
- Text-to-Speech (TTS) using Deepgram
- Speech-to-Text (STT) using Deepgram

## Setup

1. Install the required dependencies:

```bash
pip install fastapi uvicorn pydantic python-dotenv google-generativeai chromadb deepgram-sdk sentence-transformers python-multipart
```

2. Configure your API keys in the `.env` file:

```
GEMINI_API_KEY=your_gemini_api_key_here
DEEPGRAM_API_KEY=your_deepgram_api_key_here
```

3. Run the application:

```bash
python -m uvicorn main:app --reload
```

4. Access the application at http://127.0.0.1:8000

## Features

### Conversational AI

The application uses Google's Gemini API to generate emotional responses based on user prompts. The responses include both text and an associated emotion.

### Vector Database (Chroma DB)

The application uses Chroma DB for semantic caching. This allows the system to retrieve similar responses from the cache based on semantic similarity, reducing the need for repeated API calls.

### Text-to-Speech (TTS)

The application uses Deepgram's TTS API to convert text responses to speech. The speech is generated with different voice parameters based on the emotion of the response.

### Speech-to-Text (STT)

The application uses Deepgram's STT API to convert speech to text. Users can upload audio files, which are then transcribed using Deepgram.

## API Endpoints

- `/` - Main chat interface
- `/conversation` - API endpoint for generating responses
- `/audio/{file_name}` - API endpoint for retrieving audio files
- `/upload` - Interface for speech-to-text functionality
- `/upload-audio` - API endpoint for uploading and transcribing audio files

## Project Structure

- `main.py` - Main FastAPI application
- `llm_service.py` - Service for generating emotional responses using Gemini API
- `tts_service.py` - Service for text-to-speech conversion using Deepgram
- `stt_service.py` - Service for speech-to-text conversion using Deepgram
- `vector_db.py` - Service for vector database operations using Chroma DB
- `cache_manager.py` - Service for managing cache operations
- `templates/` - HTML templates for the web interface
- `static/` - Static files for the web interface
- `.env` - Environment variables for API keys