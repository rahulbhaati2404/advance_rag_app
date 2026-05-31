from fastapi import APIRouter
from core.logger import logger
from local_cache.cache import semantic_cache
from pipeline.query_optimizer import query_rewriter
from rag.reranker.reranker import DocumentReranker
from rag.retrieval.search_orchestrator import hybrid_search_engine 
from rag.generation.llm_worker import LLMResponseGenerator
from fastapi.responses import StreamingResponse


router = APIRouter()
reranker = DocumentReranker(threshold=0.7)
llm_generator = LLMResponseGenerator()


@router.post("/stream")
async def query_rag(query: str):
    """API endpoint to handle RAG queries with real-time token streaming."""
    logger.info(f"Received query: {query}")
    
    try:
        cached_answer = await semantic_cache.check_cache(query)
        if cached_answer is not None:
            logger.info("Cache hit for query")
            return cached_answer

        logger.info("Cache miss for query, executing RAG pipeline")

        query_optimization_result = await query_rewriter.optimize(query)
        logger.info(f"Query optimization result: {query_optimization_result}")
        queries_list = query_optimization_result.get("queries_to_search", [query])

        relevant = await hybrid_search_engine.search(queries_list)
        if relevant is None:
            relevant = []
        logger.info(f"Search results retrieved: {len(relevant)} chunks")

        highly_relevant_hits = reranker.rerank(query=query, chunks=relevant)
        if highly_relevant_hits is None:
            highly_relevant_hits = []
        logger.info(f"Reranking completed. {len(highly_relevant_hits)} chunks passed threshold.")
        q=query
        async def response_streamer():
            try:
                async for chunk in llm_generator.generate_response(query=queries_list,ori_query=q, reranked_docs=highly_relevant_hits):
                    if isinstance(chunk, str):
                        yield chunk
                    
                    elif isinstance(chunk, dict):
                        if chunk.get("type") == "token":
                            yield chunk.get("content", "")
                        elif chunk.get("type") == "metrics":
                            metrics_data = chunk.get("token_tracking", {})
                            logger.info(f"Stream metrics received: {metrics_data}")
                    
                    else:
                        yield str(chunk)
                        
            except Exception as stream_exc:
                logger.error(f"Error inside LLM streaming loop: {stream_exc}")
                yield f"\n[Stream interrupted due to error: {str(stream_exc)}]"

        return StreamingResponse(response_streamer(), media_type="text/plain")

    except Exception as exc:
        logger.error(f"Error processing query in RAG pipeline: {exc}")
        return {
            "query": query, 
            "answer": "An error occurred while processing the query.", 
            "error": str(exc)
        }