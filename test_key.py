import os
from dotenv import load_dotenv

print("Starting API key test...")

loaded = load_dotenv()
print("Env file loaded:", loaded)

api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    print("API key is set.")
    print("API key length:", len(api_key))
    print("API key starts with:", api_key[:8])
else:
    print("OPENAI_API_KEY is NOT set or is empty.")