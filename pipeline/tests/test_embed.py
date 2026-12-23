"""Tests for knowledge base embedding, with a stand-in encoder."""

import json

import numpy as np
import pytest

from soctriage.retrieval.embed import (
    EmbeddingMismatch,
    embed_texts,
    file_sha256,
    load_embeddings,
    write_embeddings,
)


def fake_encoder(dim=8, scale=3.0):
    """Deterministic vectors derived from the text, deliberately not normalised."""
    def encode(texts):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for j in range(dim):
                out[i, j] = ((hash((t, j)) % 1000) / 1000.0) * scale
        return out
    return encode


def test_vectors_are_l2_normalised():
    v = embed_texts(["a", "b", "c"], fake_encoder())
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6)


def test_dtype_is_float32():
    assert embed_texts(["a"], fake_encoder()).dtype == np.float32


def test_one_row_per_text_in_order():
    texts = [f"t{i}" for i in range(10)]
    v = embed_texts(texts, fake_encoder())
    assert v.shape == (10, 8)
    # Batching must not reorder.
    assert np.allclose(v, embed_texts(texts, fake_encoder(), batch_size=3))


def test_batching_covers_every_text():
    texts = [f"t{i}" for i in range(17)]
    assert embed_texts(texts, fake_encoder(), batch_size=5).shape[0] == 17


def test_zero_vectors_do_not_divide_by_zero():
    def zeros(texts):
        return np.zeros((len(texts), 4), dtype=np.float32)
    v = embed_texts(["a", "b"], zeros)
    assert np.isfinite(v).all()


def test_encoder_returning_the_wrong_count_is_caught():
    def short(texts):
        return np.zeros((len(texts) - 1, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="vectors for"):
        embed_texts(["a", "b", "c"], short)


def test_empty_input():
    assert embed_texts([], fake_encoder()).shape == (0, 0)


def test_cosine_similarity_is_a_dot_product():
    v = embed_texts(["alpha", "beta"], fake_encoder())
    dot = float(v[0] @ v[1])
    cosine = float(np.dot(v[0], v[1]) / (np.linalg.norm(v[0]) * np.linalg.norm(v[1])))
    assert dot == pytest.approx(cosine, abs=1e-6)


def _kb(tmp_path, ids=("T1110", "T1059")):
    p = tmp_path / "techniques.jsonl"
    p.write_text("\n".join(json.dumps({"technique_id": i, "text": f"text for {i}"})
                           for i in ids) + "\n", encoding="utf-8")
    return p


def test_round_trip(tmp_path):
    path = _kb(tmp_path)
    ids = ["T1110", "T1059"]
    vectors = embed_texts([f"text for {i}" for i in ids], fake_encoder())
    write_embeddings(tmp_path, vectors, ids, "test-model", file_sha256(path))

    loaded = load_embeddings(tmp_path, path)
    assert loaded.technique_ids == tuple(ids)
    assert loaded.model == "test-model"
    assert loaded.dim == 8
    assert np.allclose(loaded.vectors, vectors)


def test_sidecar_records_the_model_and_shape(tmp_path):
    path = _kb(tmp_path)
    ids = ["T1110", "T1059"]
    vectors = embed_texts([f"text for {i}" for i in ids], fake_encoder())
    _, meta_path = write_embeddings(tmp_path, vectors, ids, "bge-small", file_sha256(path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model"] == "bge-small"
    assert meta["dim"] == 8
    assert meta["count"] == 2
    assert meta["normalised"] is True
    assert meta["technique_ids"] == ids


def test_a_rebuilt_catalogue_invalidates_the_embeddings(tmp_path):
    # Row order is positional: stale vectors would retrieve every technique under
    # its neighbour's name, silently.
    path = _kb(tmp_path)
    ids = ["T1110", "T1059"]
    vectors = embed_texts([f"text for {i}" for i in ids], fake_encoder())
    write_embeddings(tmp_path, vectors, ids, "m", file_sha256(path))

    _kb(tmp_path, ids=("T1110", "T1059", "T1190"))  # catalogue rebuilt
    with pytest.raises(EmbeddingMismatch, match="no longer line up"):
        load_embeddings(tmp_path, path)


def test_row_count_disagreeing_with_the_sidecar_is_caught(tmp_path):
    path = _kb(tmp_path)
    vectors = embed_texts(["a", "b"], fake_encoder())
    write_embeddings(tmp_path, vectors, ["T1110", "T1059"], "m", file_sha256(path))
    meta_path = tmp_path / "embeddings_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["technique_ids"] = ["T1110"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EmbeddingMismatch, match="rows"):
        load_embeddings(tmp_path, path)


def test_loading_without_the_catalogue_skips_the_hash_check(tmp_path):
    path = _kb(tmp_path)
    vectors = embed_texts(["a", "b"], fake_encoder())
    write_embeddings(tmp_path, vectors, ["T1110", "T1059"], "m", file_sha256(path))
    assert load_embeddings(tmp_path).dim == 8
