from typing import List

class Chunk:
    def __init__(self, content: str, metadata: dict = None):
        self.content = content
        self.metadata = metadata or {}

class TextSplitter:
    def __init__(self):
        pass

    def split(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
        """Splits a single string into overlapping text blocks."""
        if not text or chunk_size <= 0:
            return []
            
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk_text = text[start:end]
            
            # Pack text into our standardized Chunk object
            chunks.append(Chunk(content=chunk_text))
            
            # Step forward by chunk size minus the overlap
            start += (chunk_size - overlap)
            
            # Safety break to avoid infinite loops if parameters are bad
            if chunk_size <= overlap:
                break
                
        return chunks