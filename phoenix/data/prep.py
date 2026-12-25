"""Offline dataset prep: tokenize a corpus into phoenix-tokens shards (`make data`).

  python -m phoenix.data.prep synthetic   --out data/synthetic-tiny --tokens 4M --vocab 8192
  python -m phoenix.data.prep fineweb-edu --out data/fineweb-edu-gpt2 --tokens 500M

fineweb-edu streams HuggingFaceFW/fineweb-edu (config sample-10BT) in its fixed file order and
tokenizes with tiktoken's GPT-2 BPE (vocab 50257, EOS 50256), so token ids fit uint16 and
128 MB shards hold 64M tokens. Needs the optional `prep` dependency group.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from phoenix.data.shards import DatasetManifest, ShardWriter, token_dtype
from phoenix.data.synthetic import markov_documents

DEFAULT_SHARD_BYTES = 128 * 1024 * 1024


def parse_count(s: str) -> int:
    s = s.strip().upper()
    mult = {"K": 10**3, "M": 10**6, "B": 10**9}.get(s[-1], 1)
    return int(float(s[:-1] if s[-1] in "KMB" else s) * mult)


def prep_synthetic(
    out: str | Path,
    tokens: int,
    vocab_size: int,
    seed: int = 0,
    shard_tokens: int | None = None,
) -> DatasetManifest:
    shard_tokens = shard_tokens or DEFAULT_SHARD_BYTES // token_dtype(vocab_size).itemsize
    w = ShardWriter(
        out,
        vocab_size=vocab_size,
        eos_id=vocab_size - 1,
        tokenizer="synthetic-markov",
        shard_tokens=shard_tokens,
        source={"kind": "synthetic-markov", "seed": seed, "tokens_requested": tokens},
    )
    for doc in markov_documents(seed, vocab_size, tokens):
        w.add_document(doc)
    return w.close()


def prep_fineweb_edu(
    out: str | Path,
    tokens: int,
    shard_tokens: int | None = None,
    config: str = "sample-10BT",
    revision: str | None = None,
    batch_docs: int = 1024,
    threads: int = 8,
) -> DatasetManifest:
    try:
        import datasets
        import tiktoken
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit("fineweb-edu prep needs: uv sync --group prep") from e

    repo = "HuggingFaceFW/fineweb-edu"
    # Stream order is only reproducible for a fixed revision: resolve and pin the commit.
    revision = revision or HfApi().dataset_info(repo).sha

    enc = tiktoken.get_encoding("gpt2")
    vocab, eos = enc.n_vocab, enc.eot_token
    shard_tokens = shard_tokens or DEFAULT_SHARD_BYTES // token_dtype(vocab).itemsize
    ds = load_dataset(repo, name=config, split="train", streaming=True, revision=revision)
    w = ShardWriter(
        out,
        vocab_size=vocab,
        eos_id=eos,
        tokenizer="tiktoken:gpt2",
        shard_tokens=shard_tokens,
        source={
            "kind": "hf-stream",
            "dataset": repo,
            "revision": revision,
            "config": config,
            "split": "train",
            "order": "stream order, first documents until the token budget",
            "tokens_requested": tokens,
            "versions": {"tiktoken": tiktoken.__version__, "datasets": datasets.__version__},
        },
    )
    produced, docs, first_id = 0, 0, None
    t0 = time.perf_counter()
    batch: list[str] = []

    def flush() -> bool:
        nonlocal produced, docs
        for ids in enc.encode_ordinary_batch(batch, num_threads=threads):
            ids.append(eos)
            w.add_document(np.asarray(ids, dtype=np.uint32))
            produced += len(ids)
            docs += 1
            if produced >= tokens:
                return True
        batch.clear()
        print(
            f"  {produced / 1e6:8.1f}M tokens  {docs:,} docs  "
            f"{produced / (time.perf_counter() - t0) / 1e6:.2f}M tok/s",
            flush=True,
        )
        return False

    for row in ds:
        if first_id is None:
            first_id = row.get("id")
        batch.append(row["text"])
        if len(batch) == batch_docs and flush():
            break
    else:
        if batch:
            flush()
    w.source.update(first_doc_id=first_id, docs=docs)
    return w.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="phoenix-train dataset prep")
    ap.add_argument("source", choices=["synthetic", "fineweb-edu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="4M", help="token budget, e.g. 4M, 500M, 1B")
    ap.add_argument("--shard-tokens", default=None, help="tokens per shard (default: 128 MB)")
    ap.add_argument("--vocab", type=int, default=8192, help="synthetic only")
    ap.add_argument("--seed", type=int, default=0, help="synthetic only")
    ap.add_argument("--revision", default=None, help="fineweb-edu: HF commit (default: latest)")
    args = ap.parse_args(argv)
    tokens = parse_count(args.tokens)
    shard_tokens = parse_count(args.shard_tokens) if args.shard_tokens else None
    t0 = time.perf_counter()
    if args.source == "synthetic":
        m = prep_synthetic(args.out, tokens, args.vocab, args.seed, shard_tokens)
    else:
        m = prep_fineweb_edu(args.out, tokens, shard_tokens, revision=args.revision)
    print(
        f"[prep] {args.out}: {len(m.shards)} shards, {m.total_tokens:,} tokens, "
        f"dataset_id={m.dataset_id}, {time.perf_counter() - t0:.1f}s"
    )
    if args.source == "fineweb-edu":
        # HF `datasets` streaming on its own aborts at interpreter exit (PyGILState_Release
        # fatal error) or, with torch imported, hangs; bisected in POSTMORTEM.md. Our work is
        # done and durable (manifest fsynced and renamed last), so skip interpreter teardown.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
