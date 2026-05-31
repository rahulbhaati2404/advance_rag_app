import asyncio
from copyreg import pickle
import os
import os
from typing import List
from rank_bm25 import BM25Okapi
import pickle

class BM25Indexer:
    def __init__(self, save_path="./data/bm25"):
        self.save_path = save_path
        self.indexer = None
        self.chunks = []
        os.makedirs(self.save_path, exist_ok=True)

    async def index(self, chunks: List[any]):

        """Builds an in-memory keyword search index from document chunks."""
        if not chunks:
            return

        self.chunks = chunks
        tokenized_corpus = [chunk.content.lower().split(" ") for chunk in chunks]
        
        loop = asyncio.get_running_loop()
        self.indexer = await loop.run_in_executor(None, lambda: BM25Okapi(tokenized_corpus))
        
        # Save to disk
        with open(os.path.join(self.save_path, "index.pkl"), "wb") as f:
            pickle.dump((self.chunks, self.indexer), f)

    def load(self, save_path="./data/bm25"):
        """Load index from disk if it exists."""
        self.save_path = save_path
        path = os.path.join(self.save_path, "index.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.chunks, self.indexer = pickle.load(f)

    def search(self, query: str, top_k: int = 5) -> List[any]:
        """Queries the keyword index and returns top scoring chunks."""
        if not self.indexer:
            return []
            
        tokenized_query = query.lower().split(" ")
        scores = self.indexer.get_scores(tokenized_query)
        
        # Rank documents by highest lexical match scores
        ranked_pairs = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        
        results = []
        for index, score in ranked_pairs[:top_k]:
            if score > 0: # Only keep items that actually contain target keywords
                results.append(self.chunks[index])
        return results