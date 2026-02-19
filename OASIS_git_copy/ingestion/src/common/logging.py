# src/common/logging.py

import os
import logging
import json
from datetime import datetime
from typing import Optional


class JsonFormatter(logging.Formatter):
    """
    Formats logs as JSON for Databricks job logs.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()
        }

        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_record)



def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove all existing handlers to clear the "Errno 5" stale streams
    if logger.handlers:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)

    # Add only the standard console handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(JsonFormatter())
    logger.addHandler(stream_handler)

    # Crucial for Databricks: prevent logs from leaking to the root logger
    logger.propagate = False
    
    return logger