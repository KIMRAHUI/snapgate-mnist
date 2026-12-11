"""MNIST Streamlit 로그 설정을 제공"""
from __future__ import annotations
import logging
import sys
def setup_logging(level: str = "INFO") -> logging.Logger:
    """루트 로거를 한 번 구성 -> 애플리케이션 패키지 로거 반환"""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)
    return logging.getLogger("mnist_app")
