from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from rag.config import SETTINGS
from rag.chunking import chunk_text
from rag.data import pick_text_column, pick_id_column


def _load_corpus_split():
    ds = load_dataset(SETTINGS.dataset_name, SETTINGS.corpus_config)

    if hasattr(ds, "keys"):
        if "train" in ds:
            return ds["train"]
        if "passages" in ds:
            return ds["passages"]
        if "validation" in ds:
            return ds["validation"]
        if "test" in ds:
            return ds["test"]
        return ds[list(ds.keys())[0]]

    return ds


def build_index(limit_docs: int | None = None) -> None:
    art = Path(SETTINGS.artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)
    chunks_path = art / SETTINGS.chunks_jsonl
    emb_path = art / SETTINGS.embeddings_npy

    # Load corpus (no trust_remote_code; modern datasets removed/limited it)
    corpus = _load_corpus_split()

    cols = list(corpus.column_names)
    text_col = pick_text_column(cols)
    id_col = pick_id_column(cols)

    chunks: list[dict] = []
    chunk_id = 0

    n_docs = len(corpus) if limit_docs is None else min(limit_docs, len(corpus))

    for idx in tqdm(range(n_docs), desc="Chunking corpus"):
        row = corpus[int(idx)]
        raw = row.get(text_col, "")
        source_id = str(row.get(id_col, idx)) if id_col else str(idx)

        for part in chunk_text(raw, SETTINGS.chunk_chars, SETTINGS.overlap_chars):
            chunks.append({"chunk_id": chunk_id, "source_id": source_id, "text": part})
            chunk_id += 1

    # Save chunks
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Compute embeddings
    model = SentenceTransformer(SETTINGS.embed_model)
    texts = [c["text"] for c in chunks]
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    np.save(emb_path, emb)

    print(f"Saved {len(chunks)} chunks -> {chunks_path}")
    print(f"Saved embeddings shape={emb.shape} -> {emb_path}")


if __name__ == "__main__":
    build_index()
