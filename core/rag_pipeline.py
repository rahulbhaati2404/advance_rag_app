import asyncio
import uuid
from typing import Dict, Any
from datetime import datetime
import structlog

from src.retrieval.cache import SemanticCache
from src.retrieval.query_rewriter import QueryRewriter
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.reranker import Reranker
from src.context_engineering.context_builder import ContextBuilder
from src.generation.ollama_client import OllamaClient
from src.generation.output_parser import OutputParser
from src.models.response import RAGResponse
from src.observability.metrics import Metrics

logger = structlog.get_logger(__name__)

class RAGPipeline:
    def __init__(self):
        self.cache = SemanticCache()
        self.rewriter = QueryRewriter()
        self.hybrid_search = HybridSearch()
        self.reranker = Reranker()
        self.context_builder = ContextBuilder()
        self.llm = OllamaClient()
        self.parser = OutputParser()
    
    async def query(self, user_query: str) -> RAGResponse:
        """End-to-end RAG pipeline"""
        
        query_id = str(uuid.uuid4())
        metrics = Metrics()
        
        logger.info("RAG query started", query_id=query_id, query=user_query)
        
        try:
            # Step 1: Check cache
            cached = await self.cache.get(user_query)
            if cached:
                metrics.log_cache_hit()
                return cached
            
            metrics.start_timer("query_rewrite")
            # Step 2: Rewrite query
            queries = await self.rewriter.rewrite_query(user_query)
            metrics.end_timer("query_rewrite")
            
            logger.info("Query rewritten", count=len(queries))
            
            metrics.start_timer("hybrid_search")
            # Step 3: Hybrid search (for each rewritten query)
            all_docs = []
            for q in queries:
                docs = await self.hybrid_search.search(q, k=30)
                all_docs.extend(docs)
            
            # Deduplicate
            seen = set()
            unique_docs = []
            for doc in all_docs:
                if doc["id"] not in seen:
                    seen.add(doc["id"])
                    unique_docs.append(doc)
            
            metrics.end_timer("hybrid_search")
            metrics.log_retrieval(len(unique_docs))
            
            logger.info("Documents retrieved", count=len(unique_docs))
            
            metrics.start_timer("reranking")
            # Step 4: Rerank
            reranked = await self.reranker.rerank(
                user_query,
                unique_docs[:50],  # Top 50 from search
                threshold=0.7,
                top_k=15
            )
            metrics.end_timer("reranking")
            
            logger.info("Documents reranked", count=len(reranked))
            
            metrics.start_timer("context_building")
            # Step 5: Build context
            context = self.context_builder.build_context(
                user_query,
                reranked,
                use_compression=True
            )
            metrics.end_timer("context_building")
            
            metrics.start_timer("generation")
            # Step 6: Generate response
            prompt = self._build_prompt(user_query, context)
            
            response_text = await self.llm.generate(
                model="mistral:7b",
                prompt=prompt,
                temperature=0.7,
                max_tokens=1000,
                stream=False
            )
            
            metrics.end_timer("generation")
            metrics.log_tokens(response_text)
            
            logger.info("Response generated", tokens=len(response_text.split()))
            
            metrics.start_timer("parsing")
            # Step 7: Parse output
            rag_response = self.parser.parse(response_text)
            rag_response.sources = [
                doc.get("source", "")
                for doc in reranked
            ]
            
            metrics.end_timer("parsing")
            
            # Step 8: Cache result
            await self.cache.set(user_query, rag_response.dict())
            
            metrics.finalize()
            logger.info(
                "RAG query complete",
                query_id=query_id,
                total_time_ms=metrics.total_time_ms,
                confidence=rag_response.confidence_score
            )
            
            return rag_response
        
        except Exception as e:
            logger.error("RAG pipeline error", query_id=query_id, error=str(e))
            metrics.log_error(str(e))
            raise
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build structured prompt for LLM"""
        
        return f"""You are a research assistant. Answer the question using ONLY the provided context.

CONTEXT:
{context}

QUESTION:
{query}

Provide your answer in the following JSON format:
{{
  "summary": "Your answer here",
  "citations": [
    {{"text": "quoted text from context", "source": "source name"}},
  ],
  "confidence_score": 0.0-1.0
}}

ANSWER:"""