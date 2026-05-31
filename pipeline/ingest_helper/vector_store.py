import os
import numpy as np
from typing import List
import numpy as np
from typing import List, Any
from core.logger import logger

class VectorStore:
    def __init__(self, save_path="./data/vector_store"):
        self.save_path = save_path
        self.vectors = None
        self.chunks = []
        os.makedirs(self.save_path, exist_ok=True)

    async def upsert(self, chunks: List[any], embeddings: List[List[float]]):
        self.chunks = chunks
        self.vectors = np.array(embeddings)
        
        # Save to disk
        np.save(os.path.join(self.save_path, "vectors.npy"), self.vectors)
        # We store chunks as a simple list for mapping
        with open(os.path.join(self.save_path, "chunks.pkl"), "wb") as f:
            import pickle
            pickle.dump(chunks, f)

    def load(self, save_path="./data/vector_store"):
        """Load vectors from disk."""
        self.save_path = save_path
        vec_path = os.path.join(self.save_path, "vectors.npy")
        chunk_path = os.path.join(self.save_path, "chunks.pkl")
        if os.path.exists(vec_path) and os.path.exists(chunk_path):
            self.vectors = np.load(vec_path)
            import pickle
            with open(chunk_path, "rb") as f:
                self.chunks = pickle.load(f)



    def search(self, query_vector: List[float], top_k: int = 5) -> List[Any]:
        """Performs a mathematical cosine similarity calculation to find vector matches."""
        logger.info("Starting vector search...")
        if self.vectors is None or self.vectors.size == 0:
            logger.warning("No vectors available for search.")
            return []

        q_v = np.array(query_vector)
        scores = []
        logger.info("Calculating cosine similarity scores for vector search...")
        # Calculate matching profiles across database
        for v in self.vectors:
            norm_q = np.linalg.norm(q_v)
            norm_v = np.linalg.norm(v)
            denominator = (norm_q * norm_v)
            
            if denominator == 0:
                score = 0.0
            else:
                # .item() converts numpy scalar to native Python float
                score = (np.dot(q_v, v) / denominator).item()
            scores.append(score)
                
        ranked_indices = np.argsort(scores)[::-1]
        logger.info(f"Vector search completed. Top {top_k} scores: {[scores[i] for i in ranked_indices[:top_k]]}")
        results = []
        for idx in ranked_indices[:top_k]:
            chunk = self.chunks[idx]
            # If your chunk is a numpy type, convert it to native Python
            if hasattr(chunk, 'item'):
                results.append(chunk.item())
            else:
                results.append(chunk)
            logger.info(f"Retrieved chunk: {chunk}")
        return results