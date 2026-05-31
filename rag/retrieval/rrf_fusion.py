#Reciprocal Rank Fusion (RRF)
from typing import List, Dict, Any

class RRFFusion:
    def __init__(self, k: int = 60):
        """
        k is the constant parameter for RRF. 
        60 is the standard industry default to balance high and low ranks.
        """
        self.k = k

    def compute_rrf(self, bm25_results: List[Any], vector_results: List[Any]) -> List[Dict[str, Any]]:
        """
        Combines two ranked lists using Reciprocal Rank Fusion.
        Returns a list of dictionaries containing the chunk and its calculated RRF score,
        sorted from highest to lowest score.
        """
        rrf_scores: Dict[str, Dict[str, Any]] = {}

        for rank, chunk in enumerate(bm25_results, start=1):
            # Using content as a unique identifier for mapping
            chunk_id = chunk.content 
            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = {"chunk": chunk, "score": 0.0}
            
            rrf_scores[chunk_id]["score"] += 1.0 / (self.k + rank)

        # 2. Score items from the Vector list
        for rank, chunk in enumerate(vector_results, start=1):
            chunk_id = chunk.content
            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = {"chunk": chunk, "score": 0.0}
            
            rrf_scores[chunk_id]["score"] += 1.0 / (self.k + rank)

        # 3. Sort the combined items by their calculated RRF score in descending order
        sorted_results = sorted(
            rrf_scores.values(), 
            key=lambda x: x["score"], 
            reverse=True
        )

        return sorted_results
    
rrf_fusion = RRFFusion()    