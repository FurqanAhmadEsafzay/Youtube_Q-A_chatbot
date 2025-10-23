import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", None)
if not GOOGLE_API_KEY:
    raise ValueError("Set GOOGLE_API_KEY in environment")

# Choose whichever Gemini model you have access to
GEMINI_MODEL = "gemini-2.5-flash"

# Embedding model
EMBEDDING_MODEL = "models/gemini-embedding-001"
