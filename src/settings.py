"""Runtime settings for local LLM integration."""

import os


OLLAMA_BASE_URL = os.environ.get("TOTO2_OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("TOTO2_OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("TOTO2_OLLAMA_TIMEOUT_SECONDS", "120"))
OLLAMA_CONTEXT_LENGTH = int(os.environ.get("TOTO2_OLLAMA_CONTEXT_LENGTH", "4096"))
OLLAMA_TEMPERATURE = (
    float(os.environ["TOTO2_OLLAMA_TEMPERATURE"])
    if "TOTO2_OLLAMA_TEMPERATURE" in os.environ
    else None
)
OLLAMA_SEED = (
    int(os.environ["TOTO2_OLLAMA_SEED"])
    if "TOTO2_OLLAMA_SEED" in os.environ
    else None
)
CONVERSATION_PROMPT_VERSION = os.environ.get("TOTO2_CONVERSATION_PROMPT", "v1")
if CONVERSATION_PROMPT_VERSION not in ("v1", "v2"):
    CONVERSATION_PROMPT_VERSION = "v1"
SEARCH_ENABLED = os.environ.get("TOTO2_SEARCH_ENABLED", "1") != "0"
