"""Runtime settings for local LLM integration."""

import os


OLLAMA_BASE_URL = os.environ.get("TOTO2_OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("TOTO2_OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("TOTO2_OLLAMA_TIMEOUT_SECONDS", "120"))
