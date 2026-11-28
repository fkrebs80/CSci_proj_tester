"""Replay question streams through each memory condition and log every question to a CSV."""

import argparse
import time

import pandas as pd

from common import (
    CONDITIONS, RESULTS_DIR, all_wordings, is_correct, load_embeddings,
    load_questions, load_recordings,
)
from memory import build_memory
from stream import make_stream

DEFAULT_PARAMS = {
    "sim_threshold": 0.85,
    "window": 50,
    "promote_repeats": 2,
    "decay": 0.5,
    "drop_threshold": -2.0,
}


def load_data():
    questions = load_questions()
    recordings = load_recordings()
    missing = [key for key, *_ in all_wordings(questions) if key not in recordings]
    if missing:
        raise SystemExit(f"{len(missing)} wordings have no LLM recording yet. Run: python record.py")
    vecs, embed_times = load_embeddings()
    return {
        "questions": questions,
        "answers": {q["id"]: q["answers"] for q in questions},
        "recordings": recordings,
        "vecs": vecs,
        "embed_times": embed_times,
    }


def run_condition(condition, stream, data, params, seed=0):
    memory = build_memory(condition, params)
    rows = []
    for t, (qid, w) in enumerate(stream):
        key = f"{qid}#{w}"
        rec = data["recordings"][key]
        item, source, comparisons, search_s, embed_s = None, "llm", 0, 0.0, 0.0

        if memory is not None:
            vec = data["vecs"][key]
            embed_s = data["embed_times"][key]
            start = time.perf_counter()
            item, where, comparisons = memory.lookup(vec, t)
            search_s = time.perf_counter() - start

        if item is not None:
            answer, matched_qid, source = item.answer, item.qid, where
            llm_s, tokens = 0.0, 0
        else:
            answer, matched_qid = rec["answer"], qid
            llm_s, tokens = rec["time_s"], rec["prompt_tokens"] + rec["output_tokens"]
            if memory is not None:
                memory.store(qid, data["vecs"][key], answer, t)

        if memory is not None:
            memory.tick(t)
        stm_size, ltm_size = memory.sizes() if memory is not None else (0, 0)

        rows.append({
            "seed": seed,
            "condition": condition,
            "t": t,
            "qid": qid,
            "wording": w,
            "source": source,
            "from_memory": item is not None,
            "matched_qid": matched_qid,
            "wrong_match": item is not None and matched_qid != qid,
            "correct": is_correct(answer, data["answers"][qid]),
            "time_s": embed_s + search_s + llm_s,
            "llm_s": llm_s,
            "tokens": tokens,
            "comparisons": comparisons,
            "stm_items": stm_size,
            "ltm_items": ltm_size,
            "memory_items": stm_size + ltm_size,
        })
    return rows


def run_all(data, params, seeds, length, zipf_s, conditions=CONDITIONS):
    rows = []
    for seed in seeds:
        stream = make_stream(data["questions"], length=length, zipf_s=zipf_s, seed=seed)
        for condition in conditions:
            rows += run_condition(condition, stream, data, params, seed=seed)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--length", type=int, default=1000, help="questions per stream")
    parser.add_argument("--zipf", type=float, default=1.0, help="popularity skew of the stream")
    parser.add_argument("--sim-threshold", type=float, default=DEFAULT_PARAMS["sim_threshold"])
    parser.add_argument("--window", type=int, default=DEFAULT_PARAMS["window"])
    parser.add_argument("--promote-repeats", type=int, default=DEFAULT_PARAMS["promote_repeats"])
    parser.add_argument("--decay", type=float, default=DEFAULT_PARAMS["decay"])
    parser.add_argument("--drop-threshold", type=float, default=DEFAULT_PARAMS["drop_threshold"])
    parser.add_argument("--out", default=str(RESULTS_DIR / "runs.csv"))
    args = parser.parse_args()

    params = {
        "sim_threshold": args.sim_threshold,
        "window": args.window,
        "promote_repeats": args.promote_repeats,
        "decay": args.decay,
        "drop_threshold": args.drop_threshold,
    }
    data = load_data()
    df = run_all(data, params, range(args.seeds), args.length, args.zipf)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}\nParameters: {params}\n")

    from analyze import format_summary, summarize
    print(format_summary(summarize(df)))


if __name__ == "__main__":
    main()
