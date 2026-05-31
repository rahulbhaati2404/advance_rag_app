import numpy as np
from typing import List, Any, Dict
from sentence_transformers import CrossEncoder
from core.logger import logger

class DocumentReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2", threshold: float = 0.7):
        """
        Initializes the Cross-Encoder model.
        Threshold: 0.7 means a chunk must have >= 70% confidence to be passed to the LLM.
        """
        # This downloads and initializes the lightweight local reranker model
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

        # 1. Prepare pairs: [["user query", "chunk text content #1"], ["user query", "chunk text content #2"]]
        pairs = [[query, chunk.content] for chunk in chunks]

        # 2. Compute cross-encoder scores
        raw_scores = self.model.predict(pairs)

        # 3. Convert scores to a 0.0 to 1.0 similarity range using Sigmoid math
        # (This makes applying a strict 0.7 threshold highly reliable)
        probabilities = 1 / (1 + np.exp(-raw_scores))

        reranked_results = []
        logger.info(f"Computed probabilities for all chunks. Applying threshold filter...")
        for idx, score in enumerate(probabilities):
            # Apply your semantic filter threshold
            if score >= self.threshold:
                reranked_results.append({
                    "chunk": chunks[idx],
                    "score": float(score)
                })

        # 4. Sort from highest score to lowest score
        logger.info(f"Filtering complete. {len(reranked_results)} chunks passed the threshold filter. Sorting results...")
        sorted_results = sorted(reranked_results, key=lambda x: x["score"], reverse=True)

        # 5. Extract only the Top 5 highly relevant documents
        logger.info(f"Returning top {min(5, len(sorted_results))} chunks after reranking.")
        return sorted_results[:5]  