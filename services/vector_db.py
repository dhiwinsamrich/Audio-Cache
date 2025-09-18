import os
import chromadb
from chromadb.utils import embedding_functions
import json

# Define the directory for the Chroma DB
VECTOR_DB_DIR = "./vector_db"

# Ensure the vector database directory exists
os.makedirs(VECTOR_DB_DIR, exist_ok=True)

# Initialize the Chroma client with persistent storage
client = chromadb.PersistentClient(path=VECTOR_DB_DIR)

# Create a default collection for storing conversation data
try:
    collection = client.get_collection("conversations")
    print("Using existing 'conversations' collection")
except:
    # Use sentence-transformers for embeddings
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.create_collection(
        name="conversations",
        embedding_function=sentence_transformer_ef,
        metadata={"description": "Collection for storing conversation data"}
    )
    print("Created new 'conversations' collection")

def add_to_vector_db(text: str, emotion: str, voice_id: str, audio_path: str) -> str:
    """
    Add a conversation entry to the vector database.
    
    Args:
        text: The response text
        emotion: The emotion of the response
        voice_id: The voice ID for the audio data
        audio_path: Path to the cached audio file
        
    Returns:
        The ID of the added document
    """
    # Create a unique ID for this entry
    import hashlib
    doc_id = hashlib.sha256(f"{text}_{emotion}".encode()).hexdigest()
    
    # Store the document in the collection
    collection.add(
        documents=[text],
        metadatas=[{"emotion": emotion, "voice_id": voice_id, "audio_path": audio_path}],
        ids=[doc_id]
    )
    
    return doc_id

def query_vector_db(text: str, n_results: int = 1):
    """
    Query the vector database for similar responses.
    
    Args:
        text: The query text
        n_results: Number of results to return
        
    Returns:
        List of matching documents with their metadata
    """
    results = collection.query(
        query_texts=[text],
        n_results=n_results
    )
    
    if results["ids"] and len(results["ids"][0]) > 0:
        matches = []
        for i, doc_id in enumerate(results["ids"][0]):
            matches.append({
                "id": doc_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results.get("distances", [[0]])[0][i] if results.get("distances") else 0
            })
        return matches
    
    return []

def get_by_id(doc_id: str):
    """
    Retrieve a document by its ID.
    
    Args:
        doc_id: The document ID
        
    Returns:
        The document with its metadata or None if not found
    """
    try:
        result = collection.get(ids=[doc_id])
        if result["ids"] and len(result["ids"]) > 0:
            return {
                "id": result["ids"][0],
                "text": result["documents"][0],
                "metadata": result["metadatas"][0]
            }
    except:
        pass
    
    return None