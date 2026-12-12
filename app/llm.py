"""Connection to the local Ollama model.

Every LLM call in the app goes through get_chat_model(), so swapping the model
or the provider later means changing this one file.
"""

import os

from langchain_ollama import ChatOllama

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
# Tokens the model can read per call: prompt, tool schemas and history together. Ollama
# drops the oldest tokens silently past this limit, which can cut off the system prompt.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))


def get_chat_model() -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        # 0 = always pick the most likely next word, so the same question gets the same answer.
        temperature=0,
        num_ctx=OLLAMA_NUM_CTX,
        # Without a timeout, a stuck model holds the HTTP request open forever.
        client_kwargs={"timeout": OLLAMA_TIMEOUT_SECONDS},
    )
