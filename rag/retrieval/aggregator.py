from typing import List, Dict, Any

class ChunkAggregator:
    def __init__(self, top_n: int = 30):
        """
        top_n determines how many unique chunks are allowed through.
        """
        self.top_n = top_n

    def aggregate_and_slice(self, fused_results: List[Dict[str, Any]]) -> List[Any]:
        """
        Deduplicates the fused chunks while preserving their RRF score order,
        then returns exactly up to the top N elements.
        """
        deduplicated_chunks = []
        seen_contents = set()

        for item in fused_results:
            chunk = item["chunk"]
            # Normalize or strip text slightly to ensure strict text equality matching
            identifier = chunk.content.strip()

            if identifier not in seen_contents:
                seen_contents.add(identifier)
                deduplicated_chunks.append(chunk)
            
            # Optimization: Stop early if we hit our target slice limit
            if len(deduplicated_chunks) >= self.top_n:
                break

        return deduplicated_chunks
    
aggregator = ChunkAggregator(top_n=30)