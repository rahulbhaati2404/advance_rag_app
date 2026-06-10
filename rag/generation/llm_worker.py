# File: rag/generation/llm_worker.py

import sys
import ollama
from typing import AsyncGenerator, Dict, List, Any
from core.logger import logger
from models.ollama_client import ollama_client
from core.config import settings
from context.token_counter import token_counter
from local_cache.cache import semantic_cache
from rag.generation.hallucination_checker import HallucinationChecker

model_name = settings.OLLAMA_DEFAULT_MODEL

class LLMResponseGenerator:

    def __init__(self):
        self.model_name = model_name
        self.checker = HallucinationChecker(threshold=0.65)
        self.max_attempts = 3

    async def generate_response(
        self, 
        query: str, 
        ori_query : str,
        reranked_docs: List[Dict[str, Any]],
        allow_general_knowledge: bool = False
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Streams response token-by-token. Implements a self-correction retry loop 
        against verification checks, and auto-saves to semantic cache on success.
        """
        logger.info(f"Generating response for query: {query} with {len(reranked_docs)} context documents")
        
        context_str = ""
        for idx, hit in enumerate(reranked_docs, start=1):
            chunk = hit["chunk"]
            chunk_content = chunk.content if hasattr(chunk, 'content') else chunk.get('content', '')
            context_str += f"\n[Document {idx}]:\n{chunk_content}\n"

        if allow_general_knowledge and not context_str.strip():
            system_instruction = (
                "You are an expert, professional enterprise assistant. "
                "Answer the user's question directly using your own knowledge. "
                "Be concise and do not fabricate specifics. "
                "If you are uncertain, say so briefly."
            )
        else:
            system_instruction = (
                "You are an expert, professional enterprise assistant. "
                "Answer the user's question accurately using ONLY the provided text context. "
                "If the context doesn't contain the answer, truthfully say you do not know."
            )
        
        user_prompt = f"""Context:
        {context_str}

        Question: {query}
        Answer:"""

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ]

        formatted_prompt = "\n".join([m["content"] for m in messages])
        token_count_estimate = token_counter.estimate_tokens(system_instruction + user_prompt)

        attempt = 0
        passed_verification = False
        final_collected_answer = ""
        
        input_tokens = 0
        output_tokens = 0

        while attempt < self.max_attempts and not passed_verification:
            attempt += 1
            logger.info(f"Generation attempt {attempt}/{self.max_attempts} starting...")
            final_collected_answer = ""
            
            yield {"type": "token", "content": f"\n*[Generation Attempt {attempt}/{self.max_attempts}]*\n"}

            stream = ollama_client.astream_generate(
                prompt=formatted_prompt,
                model=self.model_name
            )

            async for chunk in stream:
                if isinstance(chunk, str):
                    final_collected_answer += chunk
                    yield {"type": "token", "content": chunk}
                
                elif isinstance(chunk, dict):
                    text_chunk = chunk.get("message", {}).get("content", "") or chunk.get("response", "")
                    if text_chunk:
                        final_collected_answer += text_chunk
                        yield {"type": "token", "content": text_chunk}
                    
                    if chunk.get("done", False):
                        input_tokens += chunk.get("prompt_eval_count", 0)
                        output_tokens += chunk.get("eval_count", 0)

            
            if allow_general_knowledge and not context_str.strip():
                passed_verification = True
                logger.info("General-knowledge fallback used; skipping context-faithfulness verification.")
            else:
                logger.info(f"Validating generation consistency for attempt {attempt}...")
                is_hallucinating, confidence_score = self.checker.is_hallucinating(context_str, final_collected_answer)
                
                if not is_hallucinating:
                    logger.info(f"Pass! Generation verified faithful (Score: {confidence_score:.4f}).")
                    passed_verification = True
                else:
                    logger.warning(f" Hallucination detected! Score {confidence_score:.4f} is below threshold.")
                    if attempt < self.max_attempts:
                        yield {"type": "token", "content": "\n\n*[System detected a potential hallucination. Retrying generation...]*\n\n"}
                        formatted_prompt += " (Ensure structural phrasing shifts completely from previous outputs)"

       
        if passed_verification and not (allow_general_knowledge and not context_str.strip()):
            logger.info("Updating semantic cache with verified clean answer string...")
            await semantic_cache.update_cache(query_text=ori_query, response_text=final_collected_answer)
        elif passed_verification:
            logger.info("Skipping semantic cache update for general-knowledge fallback response.")
        else:
            logger.error(f" Failed to generate a reliable answer after {self.max_attempts} iterations.")
            yield {"type": "token", "content": "\n\n[Notice: The system could not verify the accuracy of the generated details within safety parameters.]"}

        
        logger.info("Response generation loop sequence finished. Yielding operational payload metrics...")
        yield {
            "type": "metrics",
            "token_tracking": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total": input_tokens + output_tokens
            }
        }
