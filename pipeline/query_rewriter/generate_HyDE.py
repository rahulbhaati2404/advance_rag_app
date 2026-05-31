import json
import re
from ast import List


from typing import List, Dict, Any
import ollama
from core.logger import logger

async def _generate_hyde(self, query: str) -> List[str]:
    """Generates a hypothetical answer paragraph to match against documents."""
    logger.info(f"Generating HyDE variation for: {query}")
    prompt = f"""You are a technical document writer. Write a short, single-paragraph explanation or error resolution that directly answers or completes this topic. 
            Do not write any introductory filler words like "Sure, here is...". Go straight to the answer data.

            Topic: {query}"""

    response = ollama.generate(model=self.model_name, prompt=prompt)
    hypothetical_doc = response.get("response", "").strip()
    logger.info(f"Generated HyDE document: {hypothetical_doc}")
    # In HyDE, we search using both the original short phrase and the fake paragraph answer
    return [query, hypothetical_doc] if hypothetical_doc else [query]