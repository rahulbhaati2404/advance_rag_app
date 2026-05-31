import asyncio
from typing import List
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Loads a lightweight, fast local embedding model on startup
        self.model = SentenceTransformer(model_name)

    async def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generates dense vector embeddings using a local transformer model."""
        # Run standard synchronous embedding generation inside an async thread pool
        loop = asyncio.get_running_loop()
        
        embeddings = await loop.run_in_executor(
            None, 
            lambda: self.model.encode(
                texts, 
                batch_size=batch_size, 
                show_progress_bar=False
            )
        )
        return embeddings