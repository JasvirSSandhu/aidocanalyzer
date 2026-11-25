"""
download_models.py — Pre-downloads the two Hugging Face models used by the analyzer.

Run this once during setup (setup.bat / setup.sh do it for you) so that the live
demo never has to wait for a ~200 MB download. The models are cached in the normal
Hugging Face cache folder (~/.cache/huggingface), so later runs work offline.
"""

from __future__ import annotations

import time

import config


def main() -> None:
    """Load each model once, which forces the download into the local cache."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    print(f"Downloading / loading embedding model: {config.EMBEDDING_MODEL}")
    start = time.time()
    embedder = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    dim = embedder.encode(["hello world"], normalize_embeddings=True).shape[1]
    print(f"  ok  (embedding dimension = {dim}, {time.time() - start:.1f}s)")

    print(f"Downloading / loading cross-encoder: {config.CROSS_ENCODER_MODEL}")
    start = time.time()
    reranker = CrossEncoder(config.CROSS_ENCODER_MODEL, device="cpu")
    score = reranker.predict([("payment within 30 days", "pay the invoice within thirty days")])
    print(f"  ok  (sample logit = {float(score[0]):.2f}, {time.time() - start:.1f}s)")

    print("All models are cached. The app can now run offline.")


if __name__ == "__main__":
    main()
