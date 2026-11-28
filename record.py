"""Record each wording once: the LLM's answer, response time, and tokens, plus its embedding.

Because the LLM runs at temperature 0, its answer to a given wording is the same every time,
so the experiment can replay these recordings instead of calling the LLM thousands of times.
Safe to stop and rerun: wordings that are already recorded are skipped.
"""

import argparse
import time
from collections import defaultdict

import numpy as np

from common import (
    EMBEDDINGS_PATH, RESULTS_DIR, all_wordings, is_correct, load_questions,
    load_recordings, save_recordings,
)
from llm import DEFAULT_MODEL, ask, warm_up

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"


def record_llm(questions, model):
    recordings = load_recordings()
    answers = {q["id"]: q["answers"] for q in questions}
    todo = [w for w in all_wordings(questions) if w[0] not in recordings]
    print(f"{len(recordings)} wordings already recorded, {len(todo)} to go.")
    if not todo:
        return recordings

    print(f"Warming up {model}...")
    warm_up(model)
    for n, (key, qid, _, text) in enumerate(todo, start=1):
        result = ask(text, model=model)
        result["correct"] = is_correct(result["answer"], answers[qid])
        result["model"] = model
        recordings[key] = result
        save_recordings(recordings)
        print(f"[{n}/{len(todo)}] {result['time_s']:.2f}s  {text}  ->  {result['answer']}")
    return recordings


def record_embeddings(questions, embed_model):
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(embed_model)
    embedder.encode("warm up", normalize_embeddings=True)

    keys, vectors, times = [], [], []
    for key, _, _, text in all_wordings(questions):
        start = time.perf_counter()
        vec = embedder.encode(text, normalize_embeddings=True)
        times.append(time.perf_counter() - start)
        keys.append(key)
        vectors.append(vec)

    RESULTS_DIR.mkdir(exist_ok=True)
    np.savez(EMBEDDINGS_PATH, keys=np.array(keys), vectors=np.array(vectors), times=np.array(times))
    print(f"Saved {len(keys)} embeddings (mean {1000 * np.mean(times):.1f} ms each) to {EMBEDDINGS_PATH}")


def print_llm_accuracy(questions, recordings):
    by_category = defaultdict(list)
    for key, qid, _, _ in all_wordings(questions):
        if key in recordings:
            category = next(q["category"] for q in questions if q["id"] == qid)
            by_category[category].append(recordings[key]["correct"])
    total = [c for v in by_category.values() for c in v]
    print("\nLLM accuracy on its own (per wording):")
    for category, results in sorted(by_category.items()):
        print(f"  {category:<10} {100 * np.mean(results):5.1f}%  (n={len(results)})")
    print(f"  {'overall':<10} {100 * np.mean(total):5.1f}%  (n={len(total)})")
    times = [r["time_s"] for r in recordings.values()]
    print(f"  mean LLM response time: {np.mean(times):.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--skip-llm", action="store_true", help="only (re)compute embeddings")
    args = parser.parse_args()

    questions = load_questions()
    recordings = load_recordings() if args.skip_llm else record_llm(questions, args.model)
    record_embeddings(questions, args.embed_model)
    if recordings:
        print_llm_accuracy(questions, recordings)


if __name__ == "__main__":
    main()
