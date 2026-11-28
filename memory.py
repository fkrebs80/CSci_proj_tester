"""Memory systems that sit in front of the LLM.

Time is measured in questions: the t-th question in the stream happens at time t.
"""

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(eq=False)
class MemoryItem:
    qid: str
    vec: np.ndarray
    answer: str
    created: int
    accesses: list = field(default_factory=list)


def best_match(items, vec):
    if not items:
        return None, -1.0
    sims = np.stack([item.vec for item in items]) @ vec
    i = int(np.argmax(sims))
    return items[i], float(sims[i])


class StoreEverything:
    """Keeps every answered question forever."""

    def __init__(self, sim_threshold=0.85):
        self.sim_threshold = sim_threshold
        self.items = []

    def lookup(self, vec, t):
        """Return (item or None, which store it came from, number of comparisons)."""
        item, sim = best_match(self.items, vec)
        if item is not None and sim >= self.sim_threshold:
            item.accesses.append(t)
            return item, "memory", len(self.items)
        return None, None, len(self.items)

    def store(self, qid, vec, answer, t):
        self.items.append(MemoryItem(qid, vec, answer, created=t, accesses=[t]))

    def tick(self, t):
        pass

    def sizes(self):
        return 0, len(self.items)


class HumanMemory:
    """Short-term memory feeding a long-term memory with ACT-R forgetting.

    - New answers enter short-term memory (STM) and stay for `window` questions.
    - An STM item asked again `promote_repeats` times is moved to long-term memory (LTM).
    - Unpromoted STM items are dropped when their window runs out.
    - LTM items have ACT-R base-level activation A = ln(sum_j (t - t_j)^-d)
      and are forgotten once A falls below `drop_threshold`.
    """

    def __init__(self, sim_threshold=0.85, window=50, promote_repeats=2,
                 decay=0.5, drop_threshold=-2.0):
        self.sim_threshold = sim_threshold
        self.window = window
        self.promote_repeats = promote_repeats
        self.decay = decay
        self.drop_threshold = drop_threshold
        self.stm = []
        self.ltm = []

    def activation(self, item, t):
        # +1 keeps the lag positive for an item accessed at the current step
        return math.log(sum((t - a + 1) ** -self.decay for a in item.accesses))

    def lookup(self, vec, t):
        comparisons = len(self.stm)
        item, sim = best_match(self.stm, vec)
        if item is not None and sim >= self.sim_threshold:
            item.accesses.append(t)
            if len(item.accesses) > self.promote_repeats:
                self.stm.remove(item)
                self.ltm.append(item)
            return item, "stm", comparisons

        comparisons += len(self.ltm)
        item, sim = best_match(self.ltm, vec)
        if item is not None and sim >= self.sim_threshold:
            item.accesses.append(t)
            return item, "ltm", comparisons
        return None, None, comparisons

    def store(self, qid, vec, answer, t):
        self.stm.append(MemoryItem(qid, vec, answer, created=t, accesses=[t]))

    def tick(self, t):
        self.stm = [item for item in self.stm if t - item.created < self.window]
        self.ltm = [item for item in self.ltm if self.activation(item, t) >= self.drop_threshold]

    def sizes(self):
        return len(self.stm), len(self.ltm)


def build_memory(condition, params):
    if condition == "no_memory":
        return None
    if condition == "store_everything":
        return StoreEverything(sim_threshold=params["sim_threshold"])
    if condition == "human":
        return HumanMemory(
            sim_threshold=params["sim_threshold"],
            window=params["window"],
            promote_repeats=params["promote_repeats"],
            decay=params["decay"],
            drop_threshold=params["drop_threshold"],
        )
    raise ValueError(f"unknown condition: {condition}")
