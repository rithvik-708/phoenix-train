"""Synthetic corpus for CI and the `tiny` config: documents from a seeded sparse Markov chain.

Each token (out of `active_vocab` tokens) has `branching` possible successors, so a small model
learns it quickly (unigram, then bigram) and a falling loss is a meaningful convergence signal.
The entropy floor is ln(branching). Documents end with EOS (= vocab_size - 1, never "active").

Generation is vectorized over a chunk of documents (one Python loop over positions), so
millions of tokens take about a second. Output depends only on the arguments.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def _rng(*keys: int) -> np.random.Generator:
    # NumPy's stream may change across versions; that only changes the synthetic corpus, whose
    # identity is pinned by the shard sha256s in its manifest, never the sample order.
    return np.random.default_rng([k & 0xFFFFFFFFFFFFFFFF for k in keys])


def markov_documents(
    seed: int,
    vocab_size: int,
    total_tokens: int,
    active_vocab: int = 512,
    branching: int = 4,
    min_len: int = 32,
    max_len: int = 512,
    chunk_docs: int = 2048,
) -> Iterator[np.ndarray]:
    """Yield documents (each ending in EOS) until about total_tokens have been produced."""
    if vocab_size < 3:
        raise ValueError("vocab_size too small")
    eos = vocab_size - 1
    g = _rng(seed, 0xDA7A)
    n = min(active_vocab, vocab_size - 1)
    active = g.choice(vocab_size - 1, size=n, replace=False)
    succ = g.integers(0, n, size=(n, branching))
    produced = 0
    chunk = 0
    while produced < total_tokens:
        cg = _rng(seed, 0xD0C, chunk)
        lens = cg.integers(min_len, max_len + 1, size=chunk_docs)
        state = cg.integers(0, n, size=chunk_docs)
        choice = cg.integers(0, branching, size=(chunk_docs, max_len))
        idx = np.empty((chunk_docs, max_len), dtype=np.int64)
        for t in range(max_len):
            idx[:, t] = state
            state = succ[state, choice[:, t]]
        toks = active[idx]
        for d in range(chunk_docs):
            doc = np.empty(lens[d] + 1, dtype=np.int64)
            doc[:-1] = toks[d, : lens[d]]
            doc[-1] = eos
            yield doc
            produced += doc.size
            if produced >= total_tokens:
                return
        chunk += 1
