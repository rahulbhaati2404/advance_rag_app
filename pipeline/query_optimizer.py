import json
import re
from typing import List, Dict, Any
import ollama
from core.logger import logger
from pipeline.query_rewriter.multi_query import _generate_multi_query
from pipeline.query_rewriter.generate_HyDE import _generate_hyde
from pipeline.query_rewriter.decompose_query import _decompose_query

class QueryOptimizer:
    def __init__(self, model_name: str = "llama3.2:1b"):
        self.model_name = model_name

    def _should_use_hyde(self, query: str) -> bool:
        """
        HyDE works best for vague, concept-level questions.
        It tends to hurt exact lookup queries like years, lists, schedules, and dates.
        """
        q = query.lower()
        has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", q))
        precision_keywords = {
            "holiday",
            "holidays",
            "list",
            "schedule",
            "calendar",
            "date",
            "dates",
            "deadline",
            "deadlines",
            "when",
            "table",
            "events",
        }
        has_precision_keyword = any(keyword in q for keyword in precision_keywords)

        if has_year or has_precision_keyword:
            return False

        return len(q.split()) <= 5

    async def optimize(self, query: str) -> Dict[str, Any]:
        """
        Analyzes the query and routes it to the single best optimization strategy.
        Returns a dictionary indicating the chosen strategy and the generated variations.
        """
        logger.info(f"Optimizing query: {query}")
        clean_query = query.strip()
        word_count = len(clean_query.split())

        # Rule 1: Check for Multi-part questions (Question Decomposition)
        if ";" in clean_query or " and " in clean_query.lower() or clean_query.count("?") > 1:
            strategy = "Decomposition"
            optimized_queries = await _decompose_query(self, clean_query)
            logger.info(f"Query optimized using Decomposition strategy: {optimized_queries}")

        # Rule 2: Check for short/vague phrases (HyDE)
        elif self._should_use_hyde(clean_query):
            strategy = "HyDE"
            optimized_queries = await _generate_hyde(self, clean_query)
            logger.info(f"Query optimized using HyDE strategy: {optimized_queries}")

        # Rule 3: Default Fallback for normal questions (Multi-Query)
        else:
            strategy = "Multi-Query"
            optimized_queries = await _generate_multi_query(self, clean_query)

        return {
            "original_query": query,
            "strategy_used": strategy,
            "queries_to_search": optimized_queries
        }


query_rewriter = QueryOptimizer()
