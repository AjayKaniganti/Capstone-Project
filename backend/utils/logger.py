"""
src/utils/logger.py
===================
Shared logging configuration using loguru.
Writes structured logs to logs/app.log with rotation.
"""

import sys
from pathlib import Path
from loguru import logger


def configure_logger(log_dir: str = "logs", level: str = "INFO") -> None:
    """Configure loguru for the project."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        level=level,
        colorize=True,
    )

    # File handler with rotation
    logger.add(
        f"{log_dir}/app.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        serialize=False,
    )

    # JSON structured log for evidence (D6)
    logger.add(
        f"{log_dir}/structured.jsonl",
        format="{time:YYYY-MM-DDTHH:mm:ssZ} {level} {message}",
        level="DEBUG",
        rotation="50 MB",
        serialize=True,
    )
