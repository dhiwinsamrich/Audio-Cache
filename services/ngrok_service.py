import os
import json
import logging
from pyngrok import ngrok, conf
from dotenv import load_dotenv
from typing import Optional, Dict, Any

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get ngrok auth token from environment variables
NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN")


class NgrokService:
    """Service for managing ngrok tunnels"""
    
    def __init__(self):
        """Initialize the NgrokService"""
        self.tunnel = None
        self.public_url = None
        
        # Configure ngrok if auth token is available
        if NGROK_AUTH_TOKEN:
            conf.get_default().auth_token = NGROK_AUTH_TOKEN
            logger.info("Ngrok configured with auth token")
        else:
            logger.warning("NGROK_AUTH_TOKEN not found in environment variables. Using limited ngrok features.")
    
    def start_tunnel(self, port: int = 8000) -> str:
        """Start an ngrok tunnel to the specified port
        
        Args:
            port: The local port to expose (default: 8000)
            
        Returns:
            The public URL of the tunnel
        """
        try:
            # Close any existing tunnels
            self.close_tunnel()
            
            # Start a new tunnel
            self.tunnel = ngrok.connect(port)
            self.public_url = self.tunnel.public_url
            
            logger.info(f"Ngrok tunnel started at {self.public_url}")
            return self.public_url
        except Exception as e:
            logger.error(f"Error starting ngrok tunnel: {e}")
            return f"Error: {e}"
    
    def close_tunnel(self) -> None:
        """Close the current ngrok tunnel if it exists"""
        if self.tunnel:
            try:
                ngrok.disconnect(self.tunnel.public_url)
                logger.info(f"Ngrok tunnel closed: {self.tunnel.public_url}")
                self.tunnel = None
                self.public_url = None
            except Exception as e:
                logger.error(f"Failed to close ngrok tunnel: {str(e)}")
    
    def get_tunnel_info(self) -> Dict[str, Any]:
        """Get information about the current tunnel
        
        Returns:
            A dictionary containing tunnel information
        """
        if not self.tunnel:
            return {"status": "not_running", "message": "No active tunnel"}
        
        try:
            tunnels = ngrok.get_tunnels()
            if not tunnels:
                return {"status": "not_found", "message": "No active tunnels found"}
            
            # Find our tunnel
            for tunnel in tunnels:
                if tunnel.public_url == self.public_url:
                    return {
                        "status": "running",
                        "public_url": self.public_url,
                        "proto": tunnel.proto,
                        "config": tunnel.config,
                        "metrics": tunnel.metrics
                    }
            
            return {"status": "not_found", "message": "Tunnel not found in active tunnels"}
        except Exception as e:
            logger.error(f"Failed to get tunnel info: {str(e)}")
            return {"status": "error", "message": str(e)}


# Singleton instance
ngrok_service = NgrokService()


def get_public_url(port: int = 8000) -> str:
    """Get or create a public URL for the specified port
    
    Args:
        port: The local port to expose (default: 8000)
        
    Returns:
        The public URL of the tunnel
    """
    global ngrok_service
    
    # If we already have a tunnel, return its URL
    if ngrok_service.public_url:
        return ngrok_service.public_url
    
    # Otherwise, start a new tunnel
    return ngrok_service.start_tunnel(port)


def close_all_tunnels() -> None:
    """Close all ngrok tunnels"""
    try:
        ngrok.kill()
        logger.info("All ngrok tunnels closed")
    except Exception as e:
        logger.error(f"Failed to close all ngrok tunnels: {str(e)}")