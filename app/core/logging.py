from loguru import logger
import sys
import os


def setup_logger():
    """
    Configure logging for the entire application.
    Removes default handler and adds console and file handlers.
    """
    # Remove default logger
    logger.remove()

    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)

    # =========================
    # Console Logger
    # =========================
    logger.add(
        sys.stdout,
        level="INFO",
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # =========================
    # File Logger
    # =========================
    logger.add(
        "logs/app.log",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level} | "
            "{name}:{function}:{line} | {message}"
        ),
    )

    logger.info("Logger initialized successfully")
    
    return logger


# Initialize logger on import
logger = setup_logger()

