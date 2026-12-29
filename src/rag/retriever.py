"""Hybrid BM25/semantic retrieval with reciprocal rank fusion and empty-corpus safety."""

import re
import unicodedata

from rank_bm25 import BM25Okapi

from src.core.settings import (
    HYBRID_CANDIDATE_K,
    MIN_RERANK_SCORE,
    RRF_K,
    TOP_K,
)
from src.rag.indexer import chunk_id_for


class Retriever:
    def __init__(self, collection, encoder, reranker, chunks):
        self.collection = collection
        self.encoder = encoder
        self.reranker = reranker
        self.chunks = chunks
        self._chunk_map: dict[str, dict] = {}
        legacy_counts: dict[str, int] = {}
        for chunk in chunks:
            legacy_key = f"{chunk['doc_id']}_{chunk['chunk_idx']}"
            legacy_counts[legacy_key] = legacy_counts.get(legacy_key, 0) + 1
        for chunk in chunks:
            canonical_key = chunk_id_for(chunk)
            self._chunk_map[canonical_key] = chunk
            legacy_key = f"{chunk['doc_id']}_{chunk['chunk_idx']}"
            if legacy_counts.get(legacy_key) == 1 and legacy_key not in self._chunk_map:
                self._chunk_map[legacy_key] = chunk
        self._bm25 = (
            BM25Okapi([_tokenize(chunk["text"]) for chunk in chunks])
            if chunks
            else None
        )

    def retrieve(self, query: str, category: str | None = None) -> list[dict]:
        if not self.chunks or self._bm25 is None:
            return []
        semantic_ids = self._semantic_search(query, category)
        bm25_ids = self._bm25_search(query, category)
        fused_ids = reciprocal_rank_fusion([semantic_ids, bm25_ids])
        candidate_ids = fused_ids[:HYBRID_CANDIDATE_K]
        candidates = [
            {"text": self._chunk_map[chunk_id]["text"], "meta": self._chunk_map[chunk_id]}
            for chunk_id in candidate_ids
            if chunk_id in self._chunk_map
        ]

        if not candidates:
            return []
        scores = self.reranker.predict(
            [(query, candidate["text"]) for candidate in candidates]
        )
        ranked = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        if float(ranked[0][0]) < MIN_RERANK_SCORE:
            return []
        return [
            candidate
            for score, candidate in ranked[:TOP_K]
            if float(score) >= MIN_RERANK_SCORE
        ]

    def _semantic_search(self, query: str, category: str | None) -> list[str]:
        if not self.chunks:
            return []
        query_embedding = self.encoder.encode([query]).tolist()
        where = {"category": category} if category else None
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(HYBRID_CANDIDATE_K, len(self.chunks)),
            where=where,
        )
        return result["ids"][0]

    def _bm25_search(self, query: str, category: str | None) -> list[str]:
        if not self.chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(scores, self.chunks),
            key=lambda pair: pair[0],
            reverse=True,
        )
        if category:
            ranked = [
                pair for pair in ranked
                if pair[1].get("category") == category
            ]
        return [
            chunk_id_for(chunk)
            for score, chunk in ranked[:HYBRID_CANDIDATE_K]
            if float(score) > 0
        ]


def _tokenize(text: str) -> list[str]:
    return re.findall(
        r"[^\W_]+(?:['-][^\W_]+)*",
        unicodedata.normalize("NFC", text).casefold(),
    )


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    fused = {}
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, start=1):
            fused[document_id] = fused.get(document_id, 0.0) + 1 / (k + rank)
    if not fused:
        return []
    return sorted(fused, key=fused.get, reverse=True)
