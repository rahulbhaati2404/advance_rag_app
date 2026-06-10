from pathlib import Path  
import anyio              
from fastapi import File, UploadFile

from pipeline.ingest_helper.document_loader import DocumentLoader
from pipeline.ingest_helper.text_splitter import TextSplitter
from pipeline.ingest_helper.embedder import Embedder
from pipeline.ingest_helper.bm25_indexer import BM25Indexer
from pipeline.ingest_helper.vector_store import VectorStore
from core.logger import logger 

class IndexingPipeline:
    def __init__(self):
        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
        self.embedder = Embedder()
        self.bm25 = BM25Indexer()
        self.vector_store = VectorStore()
    
    async def index_documents(self, file: UploadFile) -> dict:
        """End-to-end document indexing"""

        logger.info("Starting document Saving")
        directory_path = "data/raw"
        save_path = f"data/raw/{file.filename}"
        Path("data/raw").mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving file to: {save_path}")

        async with anyio.wrap_file(open(save_path, "wb")) as f:
            chunk_size = 1024 * 1024  # 1MB Chunks
            while chunk := await file.read(chunk_size):
                await f.write(chunk)

        logger.info(f"File saved: {save_path}")
        logger.info("Starting indexing pipeline")
        
        documents = await self.loader.load_from_directory(directory_path)

        logger.info(f"Documents loaded. Count: {len(documents)}")
    
        chunks = []
        for doc in documents:
            doc_chunks = self.splitter.split(
                doc.content,
                chunk_size=1200,
                overlap=300,
                metadata=doc.metadata,
            )
            chunks.extend(doc_chunks)
        
        logger.info(f"Chunks created. Count: {len(chunks)}")
        
        embeddings = await self.embedder.embed_batch(
            [c.content for c in chunks],
            batch_size=32
        )

        logger.info(f"Embeddings generated. Count: {len(embeddings)}")
        
        # Step 4: Index in BM25
        await self.bm25.index(chunks)
        logger.info("BM25 indexing complete")
        
        # Step 5: Store in vector DB
        await self.vector_store.upsert(chunks, embeddings)
        logger.info("Vector DB indexing complete")
        logger.info(f"Indexing complete. Documents: {len(documents)}, Chunks: {len(chunks)}, Embeddings: {len(embeddings)}")
        return {
            "status": "success",
            "documents_indexed": len(documents),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings)
        }

# Instantiate it once to be used by your router files
indexing_pipeline = IndexingPipeline()
