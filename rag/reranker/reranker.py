from core.config import settings
import numpy as np
from typing import List, Any, Dict
from sentence_transformers import CrossEncoder
from core.logger import logger

class DocumentReranker:
    def __init__(self, model_name: str = settings.CROSS_ENCODER_MODEL, threshold: float = settings.RERANKER_THRESHOLD):
        """
        Initializes the Cross-Encoder model.
        Threshold: 0.7 means a chunk must have >= 70% confidence to be passed to the LLM.
        """
        self.model = CrossEncoder(model_name)
        self.threshold = threshold

    def rerank(self, query: str, chunks: List[Any]) -> List[Dict[str, Any]]:
        """
        Pairs the query with each chunk, scores them simultaneously, 
        filters out chunks below the threshold, and outputs the top 5 records.
        """
        logger.info(f"Reranking {len(chunks)} chunks for the query: '{query}' with threshold: {self.threshold}")
        if not chunks:
            logger.warning("No chunks to rerank.")
            return []

        # Prepare pairs: [["user query", "chunk text content #1"], ["user query", "chunk text content #2"]]
        pairs = [[query, chunk.content] for chunk in chunks]

        raw_scores = self.model.predict(pairs)

        probabilities = 1 / (1 + np.exp(-raw_scores))

        reranked_results = []
        logger.info(f"Computed probabilities for all chunks. Applying threshold filter...")
        for idx, score in enumerate(probabilities):
            if score >= self.threshold:
                reranked_results.append({
                    "chunk": chunks[idx],
                    "score": float(score)
                })

        logger.info(f"Filtering complete. {len(reranked_results)} chunks passed the threshold filter. Sorting results...")
        sorted_results = sorted(reranked_results, key=lambda x: x["score"], reverse=True)

        logger.info(f"Returning top {min(5, len(sorted_results))} chunks after reranking.")
        return sorted_results[:5]  