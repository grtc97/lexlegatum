"""Quick API check: run with `python smoke_test.py` from the repo root."""
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
r = client.models.generate_content(model=os.environ["GEMINI_MODEL"], contents="Reply with OK")
print("GEMINI:", r.text)
