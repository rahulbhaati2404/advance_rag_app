import json
import re
from typing import List, Dict, Any
import ollama
from core.logger import logger


async def _generate_multi_query(self, query: str) -> List[str]:
    """Rewrites the query into 3 distinct alternative variations."""
    logger.info(f"Generating multi-query variations for: {query}")
    prompt = f"""You are an AI assistant rewriting questions for a search engine.
    Generate exactly 3 alternative versions of the user query below. 
    Each version must use different technical keywords or phrasing to capture the same intent.

    Rules:
    - Provide exactly 3 lines.
    - Do not number the lines.
    - Do not write any introduction or explanation text.

    User Query: {query}"""

    response = ollama.generate(model=self.model_name, prompt=prompt)
    raw_text = response.get("response", "").strip()
    logger.info(f"Raw multi-query response: {raw_text}")
    # Clean up lines and filter out empty or numbered rows
    lines = [re.sub(r'^\d+[\.\-\)]\s*', '', line).strip() for line in raw_text.split('\n') if line.strip()]
    return lines[:3] if lines else [query]