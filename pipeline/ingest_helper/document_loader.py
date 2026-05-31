import os
from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader
from markdownify import markdownify as md

class Document:
    def __init__(self, content: str, metadata: Dict[str, Any] = None):
        self.content = content
        self.metadata = metadata or {}

class DocumentLoader:
    def __init__(self):
        pass

    async def load_from_directory(self, directory_path: str) -> List[Document]:
        """Finds and loads all supported documents in a directory."""
        documents = []
        path = Path(directory_path)
        
        if not path.exists() or not path.is_dir():
            raise ValueError(f"Directory path does not exist or is not a directory: {directory_path}")

        # Scan for supported file extensions
        for file_path in path.rglob("*"):
            if file_path.is_file():
                ext = file_path.suffix.lower()
                try:
                    if ext == ".txt":
                        doc = self._load_txt(file_path)
                        documents.append(doc)
                    elif ext == ".pdf":
                        doc = self._load_pdf(file_path)
                        documents.append(doc)
                    elif ext == ".md":
                        doc = self._load_md(file_path)
                        documents.append(doc)
                    elif ext in [".html", ".htm"]:
                        doc = self._load_html(file_path)
                        documents.append(doc)
                except Exception as e:
                    # Skip problematic files gracefully or log them
                    print(f"Error loading file {file_path}: {e}")
                    
        return documents

    def _load_txt(self, path: Path) -> Document:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return Document(content=text, metadata={"source": str(path), "type": "txt"})

    def _load_pdf(self, path: Path) -> Document:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return Document(content=text, metadata={"source": str(path), "type": "pdf"})

    def _load_md(self, path: Path) -> Document:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return Document(content=text, metadata={"source": str(path), "type": "md"})

    def _load_html(self, path: Path) -> Document:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            html_content = f.read()
        # Convert raw HTML into clean markdown layout for the LLM
        text = md(html_content)
        return Document(content=text, metadata={"source": str(path), "type": "html"})