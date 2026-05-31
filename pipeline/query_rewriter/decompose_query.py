import json
import re
from ast import List


from typing import List, Dict, Any
import ollama
from core.logger import logger

async def _decompose_query(self, query: str) -> List[str]:
    """Splits a multi-part query into standalone sub-questions."""
    logger.info(f"Decomposing query: {query}")
    prompt = f"""The user query contains multiple separate tasks or questions. 
        Break it down into exactly 2 or 3 distinct, standalone sub-questions.

        Rules:
        - Provide each sub-question on a new line.
        - Do not number them.
        - Do not add conversational intro/outro text.

        Complex Query: {query}"""

    response = ollama.generate(model=self.model_name, prompt=prompt)
    raw_text = response.get("response", "").strip()
    logger.info(f"Raw decomposition response: {raw_text}")
    sub_queries = [re.sub(r'^\d+[\.\-\)]\s*', '', line).strip() for line in raw_text.split('\n') if line.strip()]
    return sub_queries if sub_queries else [query]