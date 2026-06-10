from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

class Chunk:
    def __init__(self, content: str, metadata: dict = None):
        self.content = content
        self.metadata = metadata or {}

class TextSplitter:
    def __init__(self, chunk_size: int = 1200, overlap: int = 300):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def split(
        self,
        text: str,
        chunk_size: int = None,
        overlap: int = None,
        metadata: Dict[str, Any] = None,
    ) -> List[Chunk]:
        """Splits a string into semantically safer chunks."""
        if not text:
            return []

        if chunk_size is not None or overlap is not None:
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size or self.chunk_size,
                chunk_overlap=overlap if overlap is not None else self.overlap,
                separators=["\n\n", "\n", " ", ""],
            )

        chunks = self.splitter.split_text(text)
        return [
            Chunk(
                content=chunk_text,
                metadata={**(metadata or {}), "chunk_index": idx},
            )
            for idx, chunk_text in enumerate(chunks)
        ]
