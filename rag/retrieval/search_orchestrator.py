import asyncio
from typing import List

from pipeline.ingest_helper.document_loader import DocumentLoader
from pipeline.ingest_helper.text_splitter import TextSplitter
from pipeline.ingest_helper.embedder import Embedder
from pipeline.ingest_helper.bm25_indexer import BM25Indexer
from pipeline.ingest_helper.vector_store import VectorStore
from rag.retrieval.rrf_fusion import rrf_fusion
from rag.retrieval.aggregator import aggregator
from core.logger import logger

class HybridSearchEngine:
    def __init__(self):
        self.bm25_indexer = BM25Indexer(save_path="./data/bm25")
        self.vector_store = VectorStore(save_path="./data/vector_store")
        self.embedder = Embedder()
        
        self.fusion_engine = rrf_fusion
        self.aggregator = aggregator
        
        # Load indices into memory
        self._load_indices()

    def _load_indices(self):
        """Loads data structures from disk locations."""
        logger.info("Loading BM25 index and Vector files from disk...")
        self.bm25_indexer.load()
        self.vector_store.load()
        logger.info("Data successfully loaded and ready for search.")

    async def search(self, queries: List[str]) -> List[any]:
        """
        Executes parallel searches for all generated queries across both 
        BM25 and Vector Stores, then fuses and deduplicates them.
        """
        all_bm25_hits = []
        all_vector_hits = []

        for query in queries:
            bm25_hits = self.bm25_indexer.search(query, top_k=20)
            all_bm25_hits.extend(bm25_hits)
            logger.info(f"BM25 search completed for query: '{query}' with {len(bm25_hits)} hits.")

            query_embeddings = await self.embedder.embed_batch([query])
            query_vector = query_embeddings[0]
            vector_hits = self.vector_store.search(query_vector, top_k=20)
            all_vector_hits.extend(vector_hits)
            logger.info(f"Vector search completed for query: '{query}' with {len(vector_hits)} hits.")
        fused_results = self.fusion_engine.compute_rrf(all_bm25_hits, all_vector_hits)
        final_top_30_chunks = self.aggregator.aggregate_and_slice(fused_results)
        logger.info(f"Search completed. Returning top {len(final_top_30_chunks)} unique chunks after fusion and aggregation.")

        return final_top_30_chunks
    
hybrid_search_engine = HybridSearchEngine()    