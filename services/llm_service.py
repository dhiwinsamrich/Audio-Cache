from google import genai
import json, os, logging
from dotenv import load_dotenv

load_dotenv(dotenv_path='config/.env')

logger = logging.getLogger(__name__)
logger.info(".env file loaded.")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print(GOOGLE_API_KEY)
MODEL_ID = os.getenv("MODEL_ID")

logger.info(f"Retrieved GOOGLE_API_KEY (last 4 chars): {GOOGLE_API_KEY[-4:] if GOOGLE_API_KEY else 'Not set'}")
logger.info(f"Retrieved MODEL_ID: {MODEL_ID}")

if not GOOGLE_API_KEY:
    logger.error("GOOGLE_API_KEY not found in environment variables.")
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")

client = genai.Client(api_key=GOOGLE_API_KEY)

def get_emotional_response(user_prompt: str) -> dict:
    logger.info(f"Received user prompt: {user_prompt}")
    try:
        system_prompt = """You are an AI assistant that analyzes user prompts and determines the primary emotion conveyed. Based on the detected emotion, you will generate a suitable response. Your output MUST be a JSON object with two keys: "emotion" (e.g., "Happy", "Sad", "Angry", "Neutral", "Excited", "Confused") and "response_text" (a short, empathetic, and relevant text response)."""
        full_prompt = f"{system_prompt}\n\nUser Prompt: {user_prompt}"
        logger.debug(f"Sending prompt to LLM: {full_prompt}")
        
        response = client.models.generate_content(model=MODEL_ID,contents=full_prompt)
        try:
            # Compatible parsing
            response_text = getattr(response, "text", None) \
                            or response.candidates[0].content.parts[0].text
            # Remove markdown code block fences if present
            if "```json" in response_text and "```" in response_text:
                try:
                    json_start = response_text.find("```json") + len("```json")
                    json_end = response_text.rfind("```")
                    response_text = response_text[json_start:json_end].strip()
                except Exception as e:
                    logger.warning(f"Error extracting JSON from markdown: {e}. Using original response_text.")
        except Exception:
            response_text = str(response)

        logger.info(f"LLM raw response: {response_text}")

        try:
            json_response = json.loads(response_text)
            if "emotion" in json_response and "response_text" in json_response:
                logger.info(f"Parsed LLM response: {json_response}")
                return json_response
            else:
                logger.warning(f"LLM response missing 'emotion' or 'response_text': {json_response}")
                return {"emotion": "Neutral", "response_text": response_text}
        except json.JSONDecodeError:
            logger.error(f"Failed to parse LLM response as JSON: {response_text}")
            return {"emotion": "Neutral", "response_text": response_text}

    except Exception as e:
        logger.error(f"Error generating content from LLM: {e}")
        return {"emotion": "Sad", "response_text": "I’m having trouble responding right now."}
