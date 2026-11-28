# Human-Inspired Memory for LLMs

CS 6795 Cognitive Science — Fall 2026 term project (Computational Model/Tool track).

## Overview

Every fresh query to an LLM costs time and tokens, even when the same question has been answered before. This project attaches a memory system to a local LLM so that frequently asked questions can be answered from memory instead of regenerated. The memory is modeled on human short-term memory, long-term memory, and forgetting.

## Research Question

> Can a memory system modeled on human short-term memory, long-term memory, and ACT-R forgetting let an LLM answer frequently asked questions faster and with fewer tokens, without losing accuracy, while keeping memory small?

## Cognitive Science Principles

1. **Short-term vs. long-term memory** (Atkinson & Shiffrin, 1968). New information enters a temporary short-term store. Only information that is rehearsed (repeated) is consolidated into long-term memory.
2. **Strengthening and forgetting** (ACT-R base-level activation; Anderson & Schooler, 1991). Each long-term memory has a strength that rises with use and decays over time:

   ```
   A = ln( sum_j  t_j^(-d) )
   ```

   where `t_j` is the time since the j-th access and `d` is the decay rate (0.5 by default). Memories whose strength falls below a threshold are forgotten, since they are not expected to be asked often enough to be worth keeping.

## How the Memory Works

1. **New question:** if there is no match in memory, the LLM answers, and the question/answer pair is stored in short-term memory.
2. **Short-term memory:** items are held for a limited window (e.g. the next 50 questions).
   - Asked again enough times within the window (e.g. 2 times) → promoted to long-term memory.
   - Otherwise → dropped when the window expires.
3. **Long-term memory:** each item has an ACT-R strength. Asking it again strengthens it; not asking it lets it decay. Items below the drop threshold are forgotten.
4. **Lookup order:** short-term memory → long-term memory → LLM.

A stored answer is reused only if the new question is semantically similar enough to the stored question (cosine similarity of sentence embeddings above a threshold).

## Experimental Conditions

| # | Condition | Description |
|---|---|---|
| 1 | No memory | The LLM answers every question (baseline). |
| 2 | Store everything | Every answer is kept forever. Highest possible reuse, but memory grows without limit. |
| 3 | Human-inspired | Short-term → long-term memory with ACT-R forgetting. |

## Measures

- **Speed:** average time per question, total tokens used, % of questions answered from memory.
- **Accuracy:** % of answers correct, and % of wrong matches (memory returns the answer to a different question).
- **Memory size:** number of stored items over time.

The key result is the tradeoff: how close the human-inspired memory gets to the reuse rate of "store everything" while keeping memory much smaller, without losing accuracy compared to the baseline.

## Data

- **Question bank:** 200 real trivia questions with known answers, each with 1–2 reworded versions (e.g. "What is the capital of France?" / "Which city is France's capital?"). Includes some look-alike pairs (e.g. Austria vs. Australia) to test for wrong matches.
- **Question stream:** ~1,000 questions sampled from the bank. A few questions are asked often and most are asked rarely, mimicking a real FAQ.

## Method Notes

- **LLM:** `llama3.2:3b` running locally through Ollama, temperature 0. Fall back to `qwen2.5:1.5b` if the 3B model is too slow.
- **Embeddings:** `sentence-transformers` (small local model) for question similarity.
- **Running time:** because temperature 0 is deterministic, each unique question wording is sent to the LLM once, and its answer, response time, and token count are recorded. All conditions are then replayed from these recorded results, which allows many random seeds without hours of LLM calls.
- **Warm-up:** one untimed LLM call before recording, so model loading time is not counted.

## Tunable Parameters

| Parameter | Default |
|---|---|
| Short-term memory window | 50 questions |
| Repeats needed for promotion | 2 |
| ACT-R decay rate `d` | 0.5 |
| Long-term drop threshold | to be tuned |
| Similarity threshold for a match | to be tuned |

## Repository Layout

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── build_questions.py  # builds questions.json
│   └── questions.json      # 200 questions, each with answers and 3 wordings
├── common.py               # paths, loading, answer grading
├── llm.py                  # Ollama client
├── record.py               # records LLM answer/time/tokens + embedding once per wording
├── stream.py               # builds the Zipf-distributed question stream
├── memory.py               # store-everything and human-inspired memory
├── run_experiment.py       # replays streams through each condition -> results/runs.csv
├── analyze.py              # summary table and figures
├── sweep.py                # tunes similarity and drop thresholds
└── results/                # generated outputs (CSVs, figures)
```

## Setup

```bash
# Install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python data/build_questions.py   # 1. build the question bank (already committed)
python record.py                 # 2. record LLM answers + embeddings (~600 LLM calls; resumable)
python sweep.py                  # 3. pick similarity and drop thresholds
python run_experiment.py         # 4. run all three conditions over 10 seeds
python analyze.py                # 5. summary table + figures in results/
```

`run_experiment.py` accepts `--sim-threshold`, `--window`, `--promote-repeats`, `--decay`, `--drop-threshold`, `--seeds`, `--length`, and `--zipf`. Use `python record.py --model qwen2.5:1.5b` for the smaller model (delete `results/llm_recordings.json` first if switching models).

## Schedule

| Day | Task |
|---|---|
| Wed 11/25 | Install Ollama, build question bank and stream, record LLM answers |
| Thu 11/26 | Build memory conditions, run experiments |
| Fri 11/27 | Analysis and figures, start writing |
| Sat 11/28 | Finish report draft |
| Sun 11/29 | IEEE formatting, appendices, submit |

## References

- R. C. Atkinson and R. M. Shiffrin, "Human memory: A proposed system and its control processes," 1968.
- J. R. Anderson and L. J. Schooler, "Reflections of the environment in memory," *Psychological Science*, 1991.
- J. R. Anderson et al., "An integrated theory of the mind," *Psychological Review*, 2004.
- P. Thagard, *Mind: Introduction to Cognitive Science*, 2nd ed., MIT Press, 2005.
