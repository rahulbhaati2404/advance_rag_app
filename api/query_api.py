from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from core.logger import logger
from local_cache.cache import semantic_cache
from pipeline.query_optimizer import query_rewriter
from rag.reranker.reranker import DocumentReranker
from rag.retrieval.search_orchestrator import hybrid_search_engine 
from rag.generation.llm_worker import LLMResponseGenerator
from core.config import settings

router = APIRouter()

reranker = DocumentReranker(threshold=settings.RERANK_THRESHOLD)
llm_generator = LLMResponseGenerator()

@router.post("/stream")
async def query_rag(query: str):
    """API endpoint to handle RAG queries with real-time token streaming."""
    logger.info(f"Received query: {query}")

    cached_answer = await semantic_cache.check_cache(query)
    if cached_answer:
        logger.info("Cache hit for query")
        return cached_answer

    try:
        logger.info("Cache miss, executing RAG pipeline")
        
        opt_result = await query_rewriter.optimize(query)
        rewritten_queries = opt_result.get("queries_to_search", [])
        queries = [query]
        for candidate in rewritten_queries:
            if candidate and candidate not in queries:
                queries.append(candidate)

        search_results = await hybrid_search_engine.search(queries) or []
        
        reranked_docs = reranker.rerank(query=query, chunks=search_results) or []
        logger.info(f"Pipeline ready: {len(reranked_docs)} docs passed reranking.")

        if not reranked_docs:
            logger.info("No relevant chunks found after retrieval; using direct LLM fallback.")
            return StreamingResponse(
                stream_llm_response(queries, query, [], allow_general_knowledge=True),
                media_type="text/plain"
            )

        return StreamingResponse(
            stream_llm_response(queries, query, reranked_docs), 
            media_type="text/plain"
        )

    except Exception as exc:
        logger.error(f"RAG pipeline error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal processing error")

async def stream_llm_response(queries, original_query, docs, allow_general_knowledge: bool = False):
    """Helper generator to handle LLM streaming logic."""
    try:
        async for chunk in llm_generator.generate_response(
            original_query,
            original_query,
            docs,
            allow_general_knowledge=allow_general_knowledge
        ):
            if isinstance(chunk, str):
                yield chunk
            elif isinstance(chunk, dict):
                if chunk.get("type") == "token":
                    yield chunk.get("content", "")
                elif chunk.get("type") == "metrics":
                    logger.info(f"Metrics: {chunk.get('token_tracking')}")
            else:
                yield str(chunk)
    except Exception as e:
        logger.error(f"Stream interrupted: {e}")
        yield f"\n[Stream interrupted: {str(e)}]"
