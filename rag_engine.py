"""
rag_engine.py — The Advanced-RAG / deep-learning core: finds which clause in Doc B
corresponds to each clause in Doc A, even when clauses are renumbered or reworded.

Pipeline (the "retrieve-then-rerank" pattern):
  1. Dense retrieval  — BGE bi-encoder embeddings stored in ChromaDB (semantic meaning).
  2. Sparse retrieval — BM25 keyword search (exact words and numbers like "30 days").
  3. RRF fusion       — merge both ranked lists into one candidate set.
  4. Cross-encoder    — a second transformer re-scores each (A, B) candidate pair precisely.
  5. Combined score + one-to-one greedy assignment → Matched / Missing / Added.

The Ingestion Agent calls index_clauses(); the Alignment Agent calls align_clauses().
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

import numpy as np

import config
from document_parser import Clause

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Model loading (once per process — models are ~130 MB + ~90 MB)
# --------------------------------------------------------------------------------------
_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def get_device() -> str:
    """Use the GPU if PyTorch can see one, otherwise the CPU (both work; these models are small)."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def get_embedder():
    """
    Bi-encoder (BAAI/bge-small-en-v1.5). A transformer reads ONE clause at a time and
    compresses it into a 384-number vector (an embedding). It was pre-trained with
    contrastive learning: texts with similar meaning are pulled close together in that
    384-d space, unrelated texts are pushed apart.
    """
    with _MODEL_LOCK:
        if "embedder" not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            logger.info("[RAG] loading embedding model %s on %s", config.EMBEDDING_MODEL, get_device())
            _MODEL_CACHE["embedder"] = SentenceTransformer(config.EMBEDDING_MODEL, device=get_device())
        return _MODEL_CACHE["embedder"]


def get_cross_encoder():
    """
    Cross-encoder (ms-marco-MiniLM-L-6-v2). Unlike the bi-encoder, it reads BOTH clauses
    together in one transformer pass, so every word of clause A can attend (cross-attention)
    to every word of clause B. That is more accurate but slower, which is why we only use it
    to re-rank a short candidate list (retrieve-then-rerank).
    """
    with _MODEL_LOCK:
        if "cross_encoder" not in _MODEL_CACHE:
            from sentence_transformers import CrossEncoder

            logger.info("[RAG] loading cross-encoder %s on %s", config.CROSS_ENCODER_MODEL, get_device())
            _MODEL_CACHE["cross_encoder"] = CrossEncoder(config.CROSS_ENCODER_MODEL, device=get_device())
        return _MODEL_CACHE["cross_encoder"]


def load_models() -> None:
    """Warm up both models (the Streamlit app calls this inside st.cache_resource)."""
    get_embedder()
    get_cross_encoder()


# --------------------------------------------------------------------------------------
# Small building blocks
# --------------------------------------------------------------------------------------
def clause_to_passage(clause: Clause) -> str:
    """Text we embed for a clause: its title plus its body."""
    return f"{clause['clause_title']}. {clause['text']}"


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Encode texts into L2-normalized embeddings (each vector has length 1).
    With unit vectors, cosine similarity = dot product: cos(a, b) = a·b / (|a||b|) = a·b.
    """
    vectors = get_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Squash raw cross-encoder logits (any real number) into a 0–1 relevance score."""
    return 1.0 / (1.0 + np.exp(-values))


def cross_encoder_scores(pairs: list[tuple[str, str]]) -> np.ndarray:
    """Score (text_a, text_b) pairs with the cross-encoder → sigmoid(logit) in [0, 1]."""
    if not pairs:
        return np.zeros(0, dtype=np.float32)
    import torch

    logits = get_cross_encoder().predict(pairs, activation_fn=torch.nn.Identity(),
                                         show_progress_bar=False, convert_to_numpy=True)
    return sigmoid(np.asarray(logits, dtype=np.float32))


_STOPWORDS = {
    "the", "of", "and", "to", "a", "an", "in", "or", "by", "for", "on", "with", "as", "at", "be",
    "this", "that", "any", "such", "is", "its", "it", "shall", "from", "which", "all",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """
    BM25 tokenizer: lowercase words + numbers. Indian digit groups are joined first so
    'INR 4,00,000' -> ['inr', '400000'] and 'thirty (30) days' -> ['thirty', '30', 'days'].
    Keeping numbers matters: dense embeddings are fuzzy about exact figures, BM25 is not.
    """
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    return [token for token in tokens if token not in _STOPWORDS]


def normalize_for_compare(text: str) -> str:
    """Whitespace- and case-insensitive form used to decide 'Unchanged'."""
    return re.sub(r"\s+", " ", text).strip().lower()


# --------------------------------------------------------------------------------------
# Indexing (per analysis run)
# --------------------------------------------------------------------------------------
_CHROMA_CLIENT = None
_INDEXES: dict[str, dict[str, Any]] = {}


def _get_chroma_client():
    """One in-memory Chroma client per process; telemetry off; nothing written to disk."""
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        import chromadb
        from chromadb.config import Settings

        _CHROMA_CLIENT = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    return _CHROMA_CLIENT


def _collection_name(run_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]", "-", run_id)
    return f"run-{safe}"[:60].strip("-._") or "run-default"


def index_clauses(clauses_a: list[Clause], clauses_b: list[Clause], run_id: str) -> dict[str, Any]:
    """
    Embed every clause of both documents and store them in a fresh Chroma collection.
    We pass our own BGE embeddings, so Chroma never downloads its default ONNX model.
    Also builds a BM25 keyword index over the Doc B clauses.
    """
    from rank_bm25 import BM25Okapi

    cleanup_index(run_id)
    passages_a = [clause_to_passage(c) for c in clauses_a]
    passages_b = [clause_to_passage(c) for c in clauses_b]
    embeddings_a = embed_texts(passages_a)
    embeddings_b = embed_texts(passages_b)

    client = _get_chroma_client()
    name = _collection_name(run_id)
    collection = client.create_collection(name=name, embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}})
    all_clauses = list(clauses_a) + list(clauses_b)
    collection.add(
        ids=[c["clause_id"] for c in all_clauses],
        embeddings=np.vstack([embeddings_a, embeddings_b]).tolist(),
        documents=passages_a + passages_b,
        metadatas=[{"doc_id": c["doc_id"], "clause_number": c["clause_number"],
                    "clause_title": c["clause_title"], "clause_id": c["clause_id"]} for c in all_clauses],
    )
    bm25 = BM25Okapi([tokenize_for_bm25(p) for p in passages_b]) if passages_b else None

    _INDEXES[run_id] = {"collection_name": name, "collection": collection, "bm25": bm25,
                        "embeddings_a": embeddings_a, "embeddings_b": embeddings_b}
    logger.info("[RAG] indexed %d A clauses + %d B clauses into Chroma collection %s",
                len(clauses_a), len(clauses_b), name)
    return {"collection": name, "count_a": len(clauses_a), "count_b": len(clauses_b),
            "embedding_dim": int(embeddings_a.shape[1]) if len(embeddings_a) else 0}


def cleanup_index(run_id: str) -> None:
    """Delete the per-run Chroma collection (keeps memory flat across many runs)."""
    entry = _INDEXES.pop(run_id, None)
    name = entry["collection_name"] if entry else _collection_name(run_id)
    try:
        _get_chroma_client().delete_collection(name)
    except Exception:
        pass  # collection did not exist


# --------------------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------------------
def reciprocal_rank_fusion(rank_lists: list[list[int]], k: int = config.RRF_K) -> dict[int, float]:
    """
    RRF: score(d) = Σ 1 / (k + rank_i(d)). Items ranked high in ANY list get a good score,
    items ranked high in BOTH lists get the best score. k = 60 dampens the top-rank bonus.
    """
    scores: dict[int, float] = {}
    for ranking in rank_lists:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def align_clauses(
    clauses_a: list[Clause],
    clauses_b: list[Clause],
    run_id: str,
    top_k: int = config.TOP_K,
    threshold: float = config.MATCH_THRESHOLD,
    weights: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """
    Align Doc A clauses to Doc B clauses. Returns:
      alignments   — matched pairs with every score and status 'unchanged' / 'changed'
      missing      — A clauses with no partner in B (deleted)
      added        — B clauses with no partner in A (new)
      score_matrix — full A×B combined/cosine/cross-encoder matrices for the heatmap
    """
    w_dense, w_ce, w_title = weights or (config.W_DENSE, config.W_CE, config.W_TITLE)
    if run_id not in _INDEXES:
        index_clauses(clauses_a, clauses_b, run_id)
    index = _INDEXES[run_id]
    n_a, n_b = len(clauses_a), len(clauses_b)
    if n_a == 0 or n_b == 0:
        return {"alignments": [], "missing": [dict(c) for c in clauses_a], "added": [dict(c) for c in clauses_b],
                "score_matrix": {"a_labels": [], "b_labels": [], "combined": [], "cosine": [], "cross_encoder": []}}

    # --- full similarity matrices -----------------------------------------------------
    emb_a, emb_b = index["embeddings_a"], index["embeddings_b"]
    cosine = emb_a @ emb_b.T  # unit vectors → dot product = cosine similarity
    titles_a = embed_texts([c["clause_title"] for c in clauses_a])
    titles_b = embed_texts([c["clause_title"] for c in clauses_b])
    title_cosine = titles_a @ titles_b.T

    passages_a = [clause_to_passage(c) for c in clauses_a]
    passages_b = [clause_to_passage(c) for c in clauses_b]
    pair_list = [(passages_a[i], passages_b[j]) for i in range(n_a) for j in range(n_b)]
    ce = cross_encoder_scores(pair_list).reshape(n_a, n_b)

    combined = w_dense * cosine + w_ce * ce + w_title * title_cosine

    # --- candidate generation: dense (Chroma) + sparse (BM25) + RRF ----------------------
    b_index_by_id = {c["clause_id"]: j for j, c in enumerate(clauses_b)}
    k = min(top_k, n_b)
    candidate_info: dict[tuple[int, int], dict[str, Any]] = {}
    for i in range(n_a):
        result = index["collection"].query(query_embeddings=[emb_a[i].tolist()], n_results=k,
                                           where={"doc_id": "B"}, include=["distances"])
        dense_ranking = [b_index_by_id[cid] for cid in result["ids"][0]]

        bm25_scores = index["bm25"].get_scores(tokenize_for_bm25(passages_a[i]))
        bm25_ranking = [int(j) for j in np.argsort(-bm25_scores)[:k] if bm25_scores[j] > 0]

        fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking])
        for j, rrf in fused.items():
            candidate_info[(i, j)] = {
                "dense_rank": dense_ranking.index(j) + 1 if j in dense_ranking else None,
                "bm25_rank": bm25_ranking.index(j) + 1 if j in bm25_ranking else None,
                "rrf_score": round(float(rrf), 5),
            }

    # --- one-to-one greedy assignment ----------------------------------------------------
    # Highest combined score first; accept a pair only if both clauses are still free and
    # the score clears the threshold. This stops two A clauses "sharing" one B clause.
    ranked_pairs = sorted(candidate_info, key=lambda pair: float(combined[pair]), reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int]] = []
    for i, j in ranked_pairs:
        if i in used_a or j in used_b or float(combined[i, j]) < threshold:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, j))

    def scores_for(i: int, j: int) -> dict[str, Any]:
        info = candidate_info.get((i, j), {"dense_rank": None, "bm25_rank": None, "rrf_score": 0.0})
        return {"cosine": round(float(cosine[i, j]), 4), "title_cosine": round(float(title_cosine[i, j]), 4),
                "ce_score": round(float(ce[i, j]), 4), "combined": round(float(combined[i, j]), 4), **info}

    alignments = []
    for i, j in sorted(matched):
        a, b = clauses_a[i], clauses_b[j]
        identical = normalize_for_compare(a["text"]) == normalize_for_compare(b["text"])
        alignments.append({
            "clause_a_id": a["clause_id"], "clause_b_id": b["clause_id"],
            "a_number": a["clause_number"], "a_title": a["clause_title"],
            "b_number": b["clause_number"], "b_title": b["clause_title"],
            "status": "unchanged" if identical else "changed",
            **scores_for(i, j),
        })

    missing = []
    for i in range(n_a):
        if i not in used_a:
            best_j = int(np.argmax(combined[i]))
            missing.append({**clauses_a[i], "best_candidate_id": clauses_b[best_j]["clause_id"],
                            "best_candidate_title": clauses_b[best_j]["clause_title"],
                            "best_combined": round(float(combined[i, best_j]), 4)})
    added = []
    for j in range(n_b):
        if j not in used_b:
            best_i = int(np.argmax(combined[:, j]))
            added.append({**clauses_b[j], "best_candidate_id": clauses_a[best_i]["clause_id"],
                          "best_candidate_title": clauses_a[best_i]["clause_title"],
                          "best_combined": round(float(combined[best_i, j]), 4)})

    logger.info("[RAG] alignment: %d matched (%d changed), %d missing, %d added",
                len(alignments), sum(a["status"] == "changed" for a in alignments), len(missing), len(added))
    return {
        "alignments": alignments,
        "missing": missing,
        "added": added,
        "score_matrix": {
            "a_labels": [f"A§{c['clause_number']} {c['clause_title']}" for c in clauses_a],
            "b_labels": [f"B§{c['clause_number']} {c['clause_title']}" for c in clauses_b],
            "combined": np.round(combined, 4).tolist(),
            "cosine": np.round(cosine, 4).tolist(),
            "cross_encoder": np.round(ce, 4).tolist(),
        },
        "settings": {"top_k": top_k, "threshold": threshold,
                     "weights": {"dense": w_dense, "cross_encoder": w_ce, "title": w_title}},
    }


if __name__ == "__main__":
    from document_parser import load_and_split

    logging.basicConfig(level=logging.INFO)
    for pair in config.SAMPLE_PAIRS.values():
        a = load_and_split(config.SAMPLE_DATA_DIR / pair / "v1.txt", "A")
        b = load_and_split(config.SAMPLE_DATA_DIR / pair / "v2.txt", "B")
        index_clauses(a, b, f"demo-{pair}")
        result = align_clauses(a, b, f"demo-{pair}", threshold=0.0)
        cleanup_index(f"demo-{pair}")
        print(f"\n=== {pair} (threshold 0 → shows every greedy pair) ===")
        for row in result["alignments"]:
            print(f"{row['a_title'][:28]:<28} ↔ {row['b_title'][:34]:<34} cos={row['cosine']:.3f} "
                  f"ce={row['ce_score']:.3f} title={row['title_cosine']:.3f} comb={row['combined']:.3f} "
                  f"{row['status']}")
