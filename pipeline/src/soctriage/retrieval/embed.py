"""Embed the ATT&CK knowledge base.

Writes `attack_kb/embeddings.npy`, one row per technique in the order they appear
in `techniques.jsonl`, and a sidecar recording which model produced them.

The sidecar is not bookkeeping. Phase 5 compares embedding models against each
other, so an embeddings file that does not say which model wrote it is a result
that cannot be attributed. It also carries the SHA-256 of `techniques.jsonl`:
rebuilding the knowledge base against a newer ATT&CK version changes the row
order, and embeddings from the previous build would then be silently misaligned,
every technique retrieved under its neighbour's name.

Vectors are L2-normalised, so cosine similarity is a dot product. That is what
the Rust service computes over a flat in-memory matrix: at 706 techniques the
index is a couple of megabytes and a full scan takes microseconds, which is why
no vector database is deployed in production.

The encoder is injected, so the file layout, the ordering and the consistency
checks are testable without downloading a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

__all__ = ["EmbeddingSet", "embed_texts", "write_embeddings", "load_embeddings",
           "sentence_transformer_encoder", "DEFAULT_MODEL"]

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

Encoder = Callable[[Sequence[str]], np.ndarray]


class EmbeddingMismatch(RuntimeError):
    """The embeddings do not belong to this knowledge base."""


@dataclass(frozen=True, slots=True)
class EmbeddingSet:
    vectors: np.ndarray          # (n, dim) float32, L2-normalised
    technique_ids: tuple[str, ...]
    model: str
    source_sha256: str

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])


def _l2_normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    # A zero vector would divide by zero and poison every later dot product.
    norms[norms == 0.0] = 1.0
    return (m / norms).astype(np.float32, copy=False)


def embed_texts(texts: Sequence[str], encoder: Encoder, batch_size: int = 64) -> np.ndarray:
    """Encode in batches and return an L2-normalised float32 matrix."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    chunks = [np.asarray(encoder(list(texts[i:i + batch_size])), dtype=np.float32)
              for i in range(0, len(texts), batch_size)]
    matrix = np.vstack(chunks)
    if matrix.shape[0] != len(texts):
        raise ValueError(f"encoder returned {matrix.shape[0]} vectors for {len(texts)} texts")
    return _l2_normalise(matrix)


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_embeddings(out_dir: Path, vectors: np.ndarray, technique_ids: Sequence[str],
                     model: str, source_sha256: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    npy = out_dir / "embeddings.npy"
    meta = out_dir / "embeddings_meta.json"
    np.save(npy, vectors.astype(np.float32, copy=False))
    meta.write_text(json.dumps({
        "model": model,
        "dim": int(vectors.shape[1]) if vectors.size else 0,
        "count": int(vectors.shape[0]),
        "normalised": True,
        "dtype": "float32",
        "techniques_sha256": source_sha256,
        "technique_ids": list(technique_ids),
    }, indent=2) + "\n", encoding="utf-8")
    return npy, meta


def load_embeddings(out_dir: Path, techniques_path: Path | None = None) -> EmbeddingSet:
    """Load the embeddings and refuse them if they do not match the catalogue."""
    meta = json.loads((out_dir / "embeddings_meta.json").read_text(encoding="utf-8"))
    vectors = np.load(out_dir / "embeddings.npy")
    ids = tuple(meta["technique_ids"])

    if vectors.shape[0] != len(ids):
        raise EmbeddingMismatch(
            f"embeddings.npy holds {vectors.shape[0]} rows, the sidecar names {len(ids)}")

    if techniques_path is not None:
        actual = file_sha256(techniques_path)
        if actual != meta["techniques_sha256"]:
            raise EmbeddingMismatch(
                f"{techniques_path} has changed since the embeddings were written "
                f"(sha256 {actual[:12]} against {str(meta['techniques_sha256'])[:12]}). "
                "Row order is positional, so the vectors no longer line up with the "
                "techniques. Rebuild them with `make kb`."
            )

    return EmbeddingSet(vectors=vectors.astype(np.float32, copy=False), technique_ids=ids,
                        model=str(meta["model"]), source_sha256=str(meta["techniques_sha256"]))


def sentence_transformer_encoder(model_name: str = DEFAULT_MODEL,
                                 prefix: str = "") -> Encoder:
    """Build an encoder. `prefix` carries the model's retrieval instruction.

    BGE and e5 models expect an instruction on the query side and none on the
    document side, so the knowledge base is embedded with no prefix and queries
    are embedded with one. Passing the wrong one silently costs retrieval
    quality without raising anything.
    """

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is not installed. Install the retrieval extra:\n"
            "    pip install sentence-transformers\n"
            f"({exc})"
        ) from exc

    model = SentenceTransformer(model_name)

    def encode(texts: Sequence[str]) -> np.ndarray:
        prepared = [prefix + t for t in texts] if prefix else list(texts)
        return model.encode(prepared, convert_to_numpy=True,
                            normalize_embeddings=False, show_progress_bar=False)

    return encode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Embed the ATT&CK knowledge base.")
    ap.add_argument("--kb", type=Path, default=Path("attack_kb"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    techniques_path = args.kb / "techniques.jsonl"
    if not techniques_path.is_file():
        ap.error(f"{techniques_path} not found; run build_kb.py first")

    rows = [json.loads(line) for line in
            techniques_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["technique_id"] for r in rows]
    texts = [r["text"] for r in rows]
    print(f"embedding {len(texts)} techniques with {args.model}", file=sys.stderr)

    encoder = sentence_transformer_encoder(args.model)
    vectors = embed_texts(texts, encoder, args.batch_size)
    npy, meta = write_embeddings(args.kb, vectors, ids, args.model,
                                 file_sha256(techniques_path))

    print(f"  {vectors.shape[0]} vectors of dimension {vectors.shape[1]} -> {npy}",
          file=sys.stderr)
    print(f"  sidecar: {meta}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
