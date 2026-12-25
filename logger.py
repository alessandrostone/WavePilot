"""
Simple logger module for WavePilot bridge.
"""

import logging
import sys


def setup_logger(name, level=logging.INFO):
    """Set up a simple logger for the bridge executable."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Only configure if not already configured
    if not logger.hasHandlers():
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(level)
        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        
        logger.addHandler(console_handler)

    return logger
