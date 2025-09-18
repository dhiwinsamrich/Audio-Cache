import hashlib
import os
import redis
from services.vector_db import add_to_vector_db, query_vector_db, get_by_id
from dotenv import load_dotenv
import logging

load_dotenv()

logger = logging.getLogger(__name__)

CACHE_DIR = "./audio_cache"
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# Initialize Redis client
try:
    redis_client = redis.StrictRedis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=False)
    # Test connection
    redis_client.ping()
    logger.info("Redis connection established")
except Exception as e:
    logger.warning(f"Redis connection failed: {e}. Using file cache only.")
    redis_client = None

# Ensure the cache directory exists
os.makedirs(CACHE_DIR, exist_ok=True)

def get_cache_key(text: str, emotion: str) -> str:
    unique_string = f'{text}_{emotion}'
    filename = f'{hashlib.sha256(unique_string.encode()).hexdigest()}.mp3'
    return os.path.join(emotion, filename)

def check_cache(key: str) -> str | None:
    # First check the exact match using the key
    file_path = os.path.join(CACHE_DIR, key)
    if os.path.exists(file_path):
        logger.debug(f"Exact file cache hit: {file_path}")
        return file_path
    
    # If no exact match, try to get the document ID from the key (without .mp3)
    doc_id = key.split(os.sep)[-1].replace(".mp3", "") # Extract doc_id from key which now includes emotion subfolder
    result = get_by_id(doc_id)
    if result and "metadata" in result and "audio_path" in result["metadata"]:
        audio_path = result["metadata"]["audio_path"]
        if os.path.exists(audio_path):
            logger.debug(f"Vector DB cache hit: {audio_path}")
            return audio_path
    
    return None

def check_semantic_cache(text: str, emotion: str, similarity_threshold: float = 0.9) -> tuple[str | None, str | None]:
    """
    Check if there's a semantically similar response in the vector database.
    
    Args:
        text: The response text to check
        emotion: The emotion of the response
        similarity_threshold: Threshold for considering a match (1.0 = exact match)
        
    Returns:
        Tuple of (path to cached audio file, voice ID) if found, (None, None) otherwise
    """
    try:
        # Query the vector database for similar responses
        results = query_vector_db(text, n_results=1)
        
        if results and len(results) > 0:
            match = results[0]
            # Calculate similarity score (1 - distance)
            similarity = 1.0 - match.get("distance", 0)
            
            logger.debug(f"Semantic cache check: similarity={similarity}, threshold={similarity_threshold}")
            
            # Check if the emotion matches and similarity is above threshold
            metadata = match.get("metadata", {})
            match_emotion = metadata.get("emotion", "")
            
            if match_emotion == emotion and similarity >= similarity_threshold:
                # Try to get voice_id from metadata, but handle missing field gracefully
                voice_id = metadata.get("voice_id")
                
                if voice_id:
                    # Try to get audio data from Redis first
                    audio_data = get_voice_from_redis(voice_id)
                    if audio_data:
                        # Save to file system cache for direct access in emotion subfolder
                        emotion_cache_dir = os.path.join(CACHE_DIR, emotion)
                        os.makedirs(emotion_cache_dir, exist_ok=True)
                        audio_path = os.path.join(emotion_cache_dir, f'{voice_id}.mp3')
                        
                        with open(audio_path, "wb") as f:
                            f.write(audio_data)
                        
                        logger.info(f"Semantic cache hit from Redis: {audio_path}")
                        return audio_path, voice_id
                
                # Fallback: try to use the audio_path if it exists and is valid
                audio_path = metadata.get("audio_path")
                if audio_path and os.path.exists(audio_path):
                    # Generate a new voice_id if missing
                    if not voice_id:
                        import uuid
                        voice_id = str(uuid.uuid4())
                        
                        # Try to save to Redis for future use
                        try:
                            with open(audio_path, "rb") as f:
                                audio_data = f.read()
                            save_voice_to_redis(voice_id, audio_data)
                        except Exception as e:
                            logger.warning(f"Failed to save to Redis: {e}")
                    
                    logger.info(f"Semantic cache hit from file: {audio_path}")
                    return audio_path, voice_id
                
                logger.warning(f"Semantic match found but no valid audio data available")
    
    except Exception as e:
        logger.error(f"Error in semantic cache check: {e}")
    
    return None, None

def save_to_cache(key: str, audio_data: bytes) -> str:
    """
    Save audio data to file cache.
    
    Args:
        key: The cache key (includes emotion subfolder)
        audio_data: The audio data to save
        
    Returns:
        The file path where the audio was saved
    """
    try:
        emotion_subfolder = os.path.dirname(key)
        emotion_cache_dir = os.path.join(CACHE_DIR, emotion_subfolder)
        os.makedirs(emotion_cache_dir, exist_ok=True)
        file_path = os.path.join(CACHE_DIR, key)
        
        with open(file_path, "wb") as f:
            f.write(audio_data)
        
        logger.debug(f"Saved audio to cache: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"Error saving to cache: {e}")
        raise

def save_to_vector_cache(text: str, emotion: str, voice_id: str, audio_path: str) -> str:
    """
    Save the response to the vector database.
    
    Args:
        text: The response text
        emotion: The emotion of the response
        voice_id: The ID of the voice data in Redis
        audio_path: The path to the cached audio file
        
    Returns:
        The ID of the added document
    """
    try:
        doc_id = add_to_vector_db(text, emotion, voice_id, audio_path)
        logger.debug(f"Saved to vector cache: doc_id={doc_id}")
        return doc_id
    except Exception as e:
        logger.error(f"Error saving to vector cache: {e}")
        # Return a dummy ID so the system can continue
        import hashlib
        return hashlib.sha256(f"{text}_{emotion}".encode()).hexdigest()

def save_voice_to_redis(voice_id: str, audio_data: bytes):
    """
    Save voice audio data to Redis.
    """
    if not redis_client:
        logger.debug("Redis not available, skipping voice save")
        return
    
    try:
        redis_client.set(voice_id, audio_data)
        logger.debug(f"Saved voice to Redis: {voice_id}")
    except Exception as e:
        logger.error(f"Error saving voice to Redis: {e}")

def get_voice_from_redis(voice_id: str) -> bytes | None:
    """
    Retrieve voice audio data from Redis.
    """
    if not redis_client:
        logger.debug("Redis not available, cannot retrieve voice")
        return None
    
    try:
        audio_data = redis_client.get(voice_id)
        if audio_data:
            logger.debug(f"Retrieved voice from Redis: {voice_id}")
        return audio_data
    except Exception as e:
        logger.error(f"Error retrieving voice from Redis: {e}")
        return None

def clear_cache():
    """
    Clear all cached data (for maintenance/debugging).
    """
    try:
        # Clear file cache
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
            os.makedirs(CACHE_DIR, exist_ok=True)
            logger.info("Cleared file cache")
        
        # Clear Redis cache
        if redis_client:
            redis_client.flushdb()
            logger.info("Cleared Redis cache")
        
        # Clear vector database would require reinitializing ChromaDB
        # This is more complex and might not be desired in all cases
        logger.info("Cache cleared successfully")
        
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")

def get_cache_stats():
    """
    Get cache statistics for monitoring.
    """
    stats = {
        "file_cache": {"exists": os.path.exists(CACHE_DIR), "size": 0, "files": 0},
        "redis_cache": {"available": redis_client is not None, "keys": 0},
        "vector_cache": {"available": True}  # ChromaDB is always available
    }
    
    try:
        # File cache stats
        if os.path.exists(CACHE_DIR):
            total_size = 0
            file_count = 0
            for root, dirs, files in os.walk(CACHE_DIR):
                file_count += len(files)
                for file in files:
                    file_path = os.path.join(root, file)
                    if os.path.exists(file_path):
                        total_size += os.path.getsize(file_path)
            
            stats["file_cache"]["size"] = total_size
            stats["file_cache"]["files"] = file_count
        
        # Redis stats
        if redis_client:
            try:
                info = redis_client.info()
                stats["redis_cache"]["keys"] = info.get("db0", {}).get("keys", 0)
            except Exception as e:
                logger.warning(f"Could not get Redis stats: {e}")
        
    except Exception as e:
        logger.error(f"Error getting cache stats: {e}")
    
    return stats