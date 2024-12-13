import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Only print to console
        # Add FileHandler here if you want to also log to a file
        # logging.FileHandler('project.log')
    ]
)

# Optionally, get a logger instance
logger = logging.getLogger(__name__)
