import requests
import numpy as np
from pathlib import Path

#running ollama server on localhost:11434 (same on all machines)
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

#how we embed
def embed (texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])

#ask the LLM for a response to a prompt
def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False, 
        "messages": [{"role": "user", "content": prompt}],
    })
    return r.json()["message"]["content"]

print(ask_llm("What is the capital of France?"))