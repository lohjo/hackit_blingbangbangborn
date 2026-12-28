import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"

# config.py raises at import time when these are empty, and the app is run with
# app/ as the working directory, so both are set up before main is imported.
os.environ.setdefault("HUGGINGFACE_API_TOKEN", "test-hf-token")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
sys.path.insert(0, str(APP_DIR))
