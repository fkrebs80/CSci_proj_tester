import numpy as np


def make_stream(questions, length=1000, zipf_s=1.0, seed=0):
    """Sample a stream of (qid, wording_index) where question popularity follows a Zipf law.

    Each seed shuffles which questions are popular, so a few are asked many times
    and most are asked rarely, like a real FAQ. Each ask uses a random wording.
    """
    rng = np.random.default_rng(seed)
    n = len(questions)
    ranks = np.empty(n)
    ranks[rng.permutation(n)] = np.arange(1, n + 1)
    weights = ranks ** -zipf_s
    picks = rng.choice(n, size=length, p=weights / weights.sum())
    return [
        (questions[i]["id"], int(rng.integers(len(questions[i]["wordings"]))))
        for i in picks
    ]
