import time

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "Answer the question with only the answer, in a few words. Do not explain."


def ask(question, model=DEFAULT_MODEL, max_tokens=32):
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": question,
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 0, "num_predict": max_tokens},
    }
    start = time.perf_counter()
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    data = response.json()
    return {
        "answer": data["response"].strip(),
        "time_s": elapsed,
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
    }


def warm_up(model=DEFAULT_MODEL):
    """Load the model into memory so loading time is not counted in any recording."""
    ask("What is 1 + 1?", model=model)
