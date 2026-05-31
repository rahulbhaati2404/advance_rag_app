import numpy as np
from typing import Optional, Dict, Any
from pipeline.ingest_helper.embedder import Embedder
from core.logger import logger

class SemanticCache:
    def __init__(self, distance_threshold: float = 0.95):
        """
        Pure Python In-Memory Semantic Cache.
        distance_threshold: 0.95 means queries must be >95% similar to hit the cache.
        """
        self.threshold = distance_threshold
        self.embedder = Embedder()
        
        # In-memory storage structures mapping to RAM
        self.cached_queries: list[str] = []
        self.cached_responses: list[str] = []
        self.cached_vectors: list[np.ndarray] = []

    async def check_cache(self, query_text: str) -> Optional[str]:
        """Checks local Python RAM memory arrays for an identical semantic query match."""
        logger.info("Checking semantic cache for query...")
        if not self.cached_vectors:
            return None

        logger.info(f"Cache size: {len(self.cached_vectors)} entries")
        query_embeddings = await self.embedder.embed_batch([query_text])
        q_v = np.array(query_embeddings[0], dtype=np.float32)

        logger.info("Calculating cosine similarity against cached vectors...")

        highest_similarity = -1.0
        best_match_idx = -1

        # 2. Math comparison calculation loops through memory array cache
        for idx, v in enumerate(self.cached_vectors):
            denominator = (np.linalg.norm(q_v) * np.linalg.norm(v))
            similarity = np.dot(q_v, v) / denominator if denominator != 0 else 0.0
            
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_match_idx = idx

        logger.info(f"Highest similarity score: {highest_similarity:.4f} for cache index {best_match_idx}")
        if highest_similarity >= self.threshold and best_match_idx != -1:
            logger.info(f"🎯 Cache Hit! (Similarity Score: {highest_similarity:.4f})")
            return self.cached_responses[best_match_idx]

        logger.info("Cache miss for query.")
        return None

    async def update_cache(self, query_text: str, response_text: str):
        """Saves target records directly into local execution process RAM."""
        query_embeddings = await self.embedder.embed_batch([query_text])
        q_v = np.array(query_embeddings[0], dtype=np.float32)
        
        self.cached_queries.append(query_text)
        self.cached_responses.append(response_text)
        self.cached_vectors.append(q_v)


semantic_cache = SemanticCache()