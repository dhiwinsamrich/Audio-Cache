import logging
import os
from logging.handlers import RotatingFileHandler

def setup_logging():
    log_directory = "logs"
    os.makedirs(log_directory, exist_ok=True)

    log_file = os.path.join(log_directory, "application.log")

    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,  # Set the minimum logging level
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            # Console handler
            logging.StreamHandler(),
            # File handler with rotation
            RotatingFileHandler(
                log_file, maxBytes=1024 * 1024 * 5, backupCount=5  # 5 MB per file, keep 5 backups
            ),
        ]
    )

    # Example of how to get a logger in other modules:
    # logger = logging.getLogger(__name__)
    # logger.info("This is an info message.")
    # logger.warning("This is a warning message.")
    # logger.error("This is an error message.")