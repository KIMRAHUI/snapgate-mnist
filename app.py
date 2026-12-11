"""Root Streamlit entrypoint for SnapGate Advanced (Conversational CLIP + MNIST CAPTCHA)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_DIR = str(_PROJECT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


def _bridge_streamlit_secrets() -> None:
    """secrets.toml이 실제로 존재하는 환경(Streamlit Cloud 등)에서만 환경변수로 연결합니다."""
    secret_paths = (
        _PROJECT_ROOT / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    )
    if not any(p.exists() for p in secret_paths):
        return
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:
        pass


_bridge_streamlit_secrets()

from mnist_app.ui.app import main  # noqa: E402

if __name__ == "__main__":
    main()
