import os
from dotenv import load_dotenv

load_dotenv()
key, model = os.environ.get("GEMINI_API_KEY"), os.environ.get("GEMINI_MODEL")
assert key and model, "GEMINI_API_KEY or GEMINI_MODEL missing from .env"

from google import genai

client = genai.Client(api_key=key)
r = client.models.generate_content(model=model, contents="Reply with the single word: ok")
print(r.text)
print(r.usage_metadata)  # shows input and output token counts reported by the provider