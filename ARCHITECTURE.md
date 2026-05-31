# Architecture

Enterprise Multi-Source RAG System

### What It Does
- Indexes PDFs, Markdown, Websites, Internal Notes
- Transforms queries (multi-query, HyDE, expansion)
- Searches with BM25 + Vector (hybrid)
- Reranks with cross-encoder
- Compresses context intelligently
- Caches semantically (not exact match)
- Returns JSON with citations and confidence

### Key Components
```
User Query
    ↓
Cache Lookup (semantic matching)
    ↓
Query Transformation (HyDE, multi-query)
    ↓
Hybrid Search (BM25 + Vector in parallel)
    ↓
Reciprocal Rank Fusion (combine results)
    ↓
Reranking (cross-encoder filtering)
    ↓
Context Engineering (compression, optimization)
    ↓
LLM Generation (streaming)
    ↓
Output Parsing (JSON validation)
    ↓
Cache Write + Metrics
```

### File Structure (Key Files)
```
retrieval/
  ├─ cache.py             (Semantic cache)
  ├─ query_rewriter.py    (HyDE, multi-query)
  ├─ hybrid_search.py     (BM25 + Vector)
  ├─ reranker.py          (Cross-encoder)
  └─ retriever.py         (Main orchestrator)

context_engineering/
  ├─ extractor.py         (Extract passages)
  ├─ compressor.py        (LLM compression)
  ├─ context_builder.py   (Build final context)
  └─ lost_in_middle.py    (Optimize placement)

indexing/
  ├─ document_loader.py   (PDF, MD, HTML, TXT)
  ├─ embedder.py          (HuggingFace embeddings)
  ├─ bm25_indexer.py      (Keyword indexing)
  └─ vector_store.py      (Qdrant/Chroma)

generation/
  ├─ ollama_client.py     (LLM calls)
  ├─ output_parser.py     (JSON parsing)
  └─ validator.py         (Schema validation)
```

### Implementation Checklist
- [ ] Document loaders - 30 mins
- [ ] Embeddings & text splitting - 1 hour
- [ ] BM25 indexing - 1 hour
- [ ] Vector DB setup - 1 hour
- [ ] Query rewriter - 1 hour
- [ ] Hybrid search + RRF - 1.5 hours
- [ ] Reranking - 1 hour
- [ ] Context engineering - 1.5 hours
- [ ] Output parsing - 45 mins
- [ ] Caching layer - 1 hour
- [ ] Main orchestrator - 1 hour
- [ ] Testing & examples - 1 hour

**Total: 10-12 hours**

### Tech Stack
- **Whoosh/Elasticsearch**: BM25 keyword search
- **Qdrant/Chroma**: Vector database
- **sentence-transformers**: Dense embeddings + cross-encoder
- **Ollama**: LLM generation
- **Pydantic**: Schema validation
- **Redis**: Semantic cache
- **tiktoken**: Token counting

### Real-World Use Cases
✓ Internal documentation search  
✓ Knowledge base Q&A  
✓ Legal/compliance research  
✓ Customer support bot  
✓ Academic research synthesis  

-----------------------------------------------------------------------
# Enterprise Multi-Source RAG System - Complete Project Guide

## 1. PROJECT DESCRIPTION

### What is an Enterprise Multi-Source Research Assistant?

The **Enterprise Multi-Source Research Assistant** is a production-grade Retrieval-Augmented Generation (RAG) system that intelligently searches through multiple data sources and synthesizes accurate, cited answers. Unlike simple chatbots, this system:

#### Core Capabilities
- **Multi-Source Indexing**: Ingest PDFs, Markdown, Websites, Internal Notes, Documentation
- **Hybrid Search**: Combine keyword (BM25) + semantic (vector) search for best results
- **Query Intelligence**: Transform queries using HyDE, multi-query generation, decomposition
- **Context Engineering**: Intelligently compress & optimize context for LLM
- **Semantic Caching**: Cache responses based on query similarity (not exact match)
- **Structured Output**: Return JSON with citations, confidence scores, metadata
- **Production Observability**: Track tokens, latency, retrieval quality, trace execution

### Real-World Use Cases

1. **Internal Documentation Bot**: Search company knowledge base, wikis, policies
2. **Legal/Compliance Research**: Find relevant cases, regulations, requirements
3. **Technical Support**: Search docs, FAQs, tickets for solutions
4. **Academic Research**: Aggregate findings from papers, books, notes
5. **Product Support**: Answer customer questions from docs + KB articles
6. **Enterprise QA**: Replace traditional search with intelligent Q&A

### Why This Matters

| Problem | RAG Solution |
|---------|--------------|
| Keywords miss semantic intent | Hybrid search + reranking |
| Generic LLM responses lack citations | Structured output + source tracking |
| High latency from document search | Caching + parallel execution |
| LLM hallucinates about data | Context compression + confidence scoring |
| Can't update knowledge dynamically | Cache invalidation on source changes |
| No insight into system performance | Full observability + metrics |

---

## 2. DETAILED PROJECT ARCHITECTURE

### High-Level Flow

```
User Query
    ↓
Cache Check (Hit? → Return cached response)
    ↓
Query Transformation (Multi-query, HyDE, expansion)
    ↓
Hybrid Search (Parallel: BM25 + Vector)
    ↓
Reciprocal Rank Fusion (Combine results, dedup)
    ↓
Reranking (Cross-encoder, semantic filtering)
    ↓
Context Extraction & Compression
    ↓
LLM Generation (Streaming)
    ↓
Structured Output Parsing (JSON validation)
    ↓
Cache Write (Store with TTL)
    ↓
Response + Observability Metrics
```

### Technology Stack

```
┌─────────────────────────────────────────────────────────────┐
│                    PIPELINE COMPONENTS                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  LAYER 0: INPUT                                             │
│  ├─ User Query (string)                                     │
│  └─ Source Files (PDF, MD, HTML, TXT)                       │
│                                                              │
│  LAYER 1: CACHE                                             │
│  ├─ Technology: Redis / In-Memory LRU Cache                │
│  ├─ Match Method: Embedding similarity (>0.95)             │
│  └─ Storage: Embedding + Response pairs                     │
│                                                              │
│  LAYER 2: QUERY TRANSFORMATION                              │
│  ├─ Multi-Query Generation (generate 3 variants)           │
│  ├─ HyDE (generate hypothetical answer)                     │
│  ├─ Query Expansion (synonyms, related terms)              │
│  └─ Question Decomposition (break into sub-questions)      │
│                                                              │
│  LAYER 3: HYBRID SEARCH (PARALLEL)                          │
│  ├─ BM25 Search (Elasticsearch / Whoosh)                   │
│  │  └─ Keyword matching, TF-IDF scoring                    │
│  ├─ Vector Search (Qdrant / Chroma)                        │
│  │  └─ Dense embeddings, HNSW indexing                     │
│  ├─ Reciprocal Rank Fusion (RRF)                           │
│  │  └─ Combine BM25 + Vector scores                        │
│  └─ Output: Top 30 documents (merged)                      │
│                                                              │
│  LAYER 4: RERANKING                                         │
│  ├─ Cross-Encoder Model (HuggingFace)                      │
│  ├─ Re-score top 30 results                                │
│  ├─ Semantic filtering (confidence > 0.7)                  │
│  └─ Output: Top 10-15 documents                            │
│                                                              │
│  LAYER 5: CONTEXT ENGINEERING                               │
│  ├─ Extract relevant passages                              │
│  ├─ Token budgeting (e.g., 2000 tokens max)               │
│  ├─ Lost-in-middle mitigation (alternate placement)        │
│  ├─ Semantic deduplication (remove redundant info)         │
│  └─ Output: Compressed context (markdown format)           │
│                                                              │
│  LAYER 6: LLM GENERATION                                    │
│  ├─ Model: Ollama (mistral:7b, llama2:13b)                │
│  ├─ Input: Context + Structured prompt                     │
│  ├─ Output: Streaming JSON response                        │
│  └─ Tracking: Token count, latency                         │
│                                                              │
│  LAYER 7: OUTPUT PARSING                                    │
│  ├─ Extract JSON from response                             │
│  ├─ Validate schema (Pydantic)                             │
│  ├─ Extract citations & sources                            │
│  └─ Calculate confidence score                             │
│                                                              │
│  LAYER 8: CACHE WRITE                                       │
│  ├─ Store query embedding + response                       │
│  ├─ TTL: 7 days (configurable)                             │
│  └─ Invalidation: On source update                         │
│                                                              │
│  LAYER 9: OBSERVABILITY                                     │
│  ├─ Token metrics (input, output, cost)                    │
│  ├─ Latency tracking (per-component)                       │
│  ├─ Retrieval metrics (precision, MRR)                     │
│  ├─ Trace visualization (timeline)                         │
│  └─ Storage: SQLite + JSON logs                            │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. COMPLETE FILE STRUCTURE

```
enterprise-rag-system/
├── README.md
├── requirements.txt
├── .env.example
├── pyproject.toml
│
├── config/
│   ├── __init__.py
│   ├── settings.py              # Configuration manager
│   ├── models.yaml              # Model definitions
│   └── logging_config.yaml
│
├── src/
│   ├── __init__.py
│   │
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── document_loader.py   # PDF, Markdown, HTML, TXT loaders
│   │   ├── text_splitter.py     # Chunk documents smartly
│   │   ├── embedder.py          # HuggingFace embeddings
│   │   ├── bm25_indexer.py      # Keyword indexing (Whoosh/ES)
│   │   ├── vector_store.py      # Qdrant/Chroma operations
│   │   └── pipeline.py          # End-to-end indexing
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── cache.py             # Semantic cache (Redis/LRU)
│   │   ├── query_rewriter.py    # Multi-query, HyDE, expansion
│   │   ├── bm25_retriever.py    # Keyword search
│   │   ├── vector_retriever.py  # Vector search
│   │   ├── hybrid_search.py     # RRF fusion
│   │   ├── reranker.py          # Cross-encoder reranking
│   │   └── retriever.py         # Main retrieval orchestrator
│   │
│   ├── context_engineering/
│   │   ├── __init__.py
│   │   ├── extractor.py         # Extract passages from docs
│   │   ├── compressor.py        # Compress using LLM
│   │   ├── context_builder.py   # Build final context
│   │   ├── token_counter.py     # Count tokens
│   │   └── lost_in_middle.py    # Optimize context placement
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── ollama_client.py     # Ollama integration
│   │   ├── prompt_builder.py    # Structure prompts
│   │   ├── output_parser.py     # Parse structured output
│   │   └── validator.py         # Schema validation (Pydantic)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request.py           # Pydantic request models
│   │   ├── response.py          # Pydantic response models
│   │   ├── schemas.py           # Shared schemas
│   │   └── document.py          # Document model
│   │
│   ├── observability/
│   │   ├── __init__.py
│   │   ├── logger.py            # Structured logging
│   │   ├── metrics.py           # Metrics collection
│   │   ├── tracer.py            # Execution tracing
│   │   ├── database.py          # SQLite history
│   │   └── dashboard.py         # Web UI (FastAPI)
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py      # Main RAG orchestrator
│   │
│   └── utils/
│       ├── __init__.py
│       ├── file_handler.py
│       ├── text_processor.py
│       └── constants.py
│
├── tests/
│   ├── __init__.py
│   ├── test_indexing.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   ├── test_rag_pipeline.py
│   └── fixtures/
│       ├── sample_docs/
│       └── test_queries.json
│
├── examples/
│   ├── simple_example.py
│   ├── multi_source_example.py
│   ├── api_server_example.py
│   └── benchmark_example.py
│
├── scripts/
│   ├── setup_ollama.sh
│   ├── index_documents.py
│   ├── run_rag.py
│   ├── run_dashboard.py
│   └── benchmark.py
│
├── data/
│   ├── documents/              # Source documents (PDF, MD, etc)
│   ├── embeddings/             # Vector DB storage
│   ├── cache/                  # Cache files
│   └── logs/                   # Log files
│
└── docs/
    ├── README.md
    ├── ARCHITECTURE.md
    └── API.md
```

---

## 4. IMPLEMENTATION PLAN (LOCAL PC WITH OLLAMA)

### Phase 1: Environment Setup (30 mins)

#### Step 1.1: Install Dependencies
```bash
python3.10 -m venv venv
source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

**requirements.txt:**
```
ollama==0.1.25
pydantic==2.5.0
pydantic-settings==2.1.0
structlog==24.1.0
python-dotenv==1.0.0
fastapi==0.109.0
uvicorn==0.27.0
httpx==0.25.0
numpy==1.24.0
scikit-learn==1.3.0
whoosh==2.7.4
qdrant-client==2.7.0
sentence-transformers==2.2.2
pdfplumber==0.10.0
markdown==3.5.0
redis==5.0.0
instructor==1.2.0
pyyaml==6.0
pytest==7.4.0
```

#### Step 1.2: Verify Ollama & Download Models
```bash
ollama serve  # Start in background

# Download models
ollama pull mistral:7b
ollama pull neural-chat:7b

# Verify
ollama list
```

### Phase 2: Core Components (8-10 hours)

#### Step 2.1: Configuration & Models
**File: `config/settings.py`**
```python
from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    # Ollama
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_TIMEOUT: int = 300
    GENERATION_MODEL: str = "mistral:7b"
    
    # Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    
    # Retrieval
    TOP_K_RETRIEVAL: int = 30
    TOP_K_RERANKED: int = 15
    RERANKER_THRESHOLD: float = 0.7
    
    # Caching
    CACHE_TTL: int = 604800  # 7 days
    CACHE_SIMILARITY_THRESHOLD: float = 0.95
    REDIS_URL: str = "redis://localhost:6379"
    
    # Context
    MAX_CONTEXT_TOKENS: int = 2000
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    
    # Observability
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/rag.log"
    DB_PATH: str = "data/rag.db"
    
    # Vector DB
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    VECTOR_DB_PATH: str = "data/qdrant"

settings = Settings()
```

#### Step 2.2: Document Indexing Pipeline
**File: `src/indexing/pipeline.py`**
```python
from pathlib import Path
from typing import List
import asyncio
from .document_loader import DocumentLoader
from .text_splitter import TextSplitter
from .embedder import Embedder
from .bm25_indexer import BM25Indexer
from .vector_store import VectorStore
import structlog

logger = structlog.get_logger(__name__)

class IndexingPipeline:
    def __init__(self):
        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
        self.embedder = Embedder()
        self.bm25 = BM25Indexer()
        self.vector_store = VectorStore()
    
    async def index_documents(self, docs_path: str) -> dict:
        """End-to-end document indexing"""
        
        logger.info("Starting indexing pipeline", path=docs_path)
        
        # Step 1: Load documents
        documents = await self.loader.load_from_directory(docs_path)
        logger.info("Documents loaded", count=len(documents))
        
        # Step 2: Split into chunks
        chunks = []
        for doc in documents:
            doc_chunks = self.splitter.split(
                doc.content,
                chunk_size=500,
                overlap=50
            )
            chunks.extend(doc_chunks)
        
        logger.info("Chunks created", count=len(chunks))
        
        # Step 3: Generate embeddings (parallel)
        embeddings = await self.embedder.embed_batch(
            [c.content for c in chunks],
            batch_size=32
        )
        
        # Step 4: Index in BM25
        await self.bm25.index(chunks)
        logger.info("BM25 indexing complete")
        
        # Step 5: Store in vector DB
        await self.vector_store.upsert(chunks, embeddings)
        logger.info("Vector DB indexing complete")
        
        return {
            "status": "success",
            "documents_indexed": len(documents),
            "chunks_created": len(chunks),
            "embeddings_generated": len(embeddings)
        }
```

#### Step 2.3: Query Rewriter
**File: `src/retrieval/query_rewriter.py`**
```python
import json
from typing import List
from llm.ollama_client import OllamaClient
import structlog

logger = structlog.get_logger(__name__)

class QueryRewriter:
    def __init__(self, model: str = "mistral:7b"):
        self.llm = OllamaClient()
        self.model = model
    
    async def rewrite_query(self, query: str) -> List[str]:
        """Generate multiple query variants using different strategies"""
        
        # Strategy 1: Multi-query generation
        multi_query = await self._multi_query(query)
        
        # Strategy 2: HyDE (generate hypothetical answer)
        hyde_query = await self._hyde(query)
        
        # Strategy 3: Query expansion
        expanded = await self._expand_query(query)
        
        # Combine all
        queries = [query] + multi_query + [hyde_query] + expanded
        return list(set(queries))  # Remove duplicates
    
    async def _multi_query(self, query: str) -> List[str]:
        """Generate 2-3 alternative phrasings"""
        
        prompt = f"""Generate 2 alternative phrasings of this query for search:
Query: "{query}"

Return JSON: {{"variants": ["...", "..."]}}"""
        
        response = await self.llm.generate(
            self.model,
            prompt,
            temperature=0.7,
            max_tokens=200
        )
        
        try:
            result = json.loads(response)
            return result.get("variants", [])
        except:
            return []
    
    async def _hyde(self, query: str) -> str:
        """HyDE: Generate hypothetical answer then use as query"""
        
        prompt = f"""Write a brief hypothetical answer to this question:
"{query}"

Answer (2-3 sentences):"""
        
        answer = await self.llm.generate(
            self.model,
            prompt,
            temperature=0.7,
            max_tokens=150
        )
        
        return answer.strip()
    
    async def _expand_query(self, query: str) -> List[str]:
        """Add synonyms and related concepts"""
        
        prompt = f"""List 2 related search terms or synonyms for: "{query}"

Return JSON: {{"related": ["...", "..."]}}"""
        
        response = await self.llm.generate(
            self.model,
            prompt,
            temperature=0.5,
            max_tokens=100
        )
        
        try:
            result = json.loads(response)
            return result.get("related", [])
        except:
            return []
```

#### Step 2.4: Hybrid Search with RRF
**File: `src/retrieval/hybrid_search.py`**
```python
import asyncio
from typing import List, Dict, Tuple
from .bm25_retriever import BM25Retriever
from .vector_retriever import VectorRetriever
import structlog

logger = structlog.get_logger(__name__)

class HybridSearch:
    def __init__(self):
        self.bm25 = BM25Retriever()
        self.vector = VectorRetriever()
    
    async def search(self, query: str, k: int = 30) -> List[Dict]:
        """Hybrid search: BM25 + Vector with RRF fusion"""
        
        logger.info("Starting hybrid search", query=query, k=k)
        
        # Parallel execution
        bm25_results, vector_results = await asyncio.gather(
            self.bm25.search(query, k=k),
            self.vector.search(query, k=k)
        )
        
        logger.info(
            "Search results",
            bm25_count=len(bm25_results),
            vector_count=len(vector_results)
        )
        
        # RRF Fusion
        fused = self._reciprocal_rank_fusion(
            bm25_results,
            vector_results
        )
        
        # Sort and return top-k
        return sorted(
            fused,
            key=lambda x: x["score"],
            reverse=True
        )[:k]
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Dict],
        vector_results: List[Dict],
        k: int = 60
    ) -> List[Dict]:
        """
        RRF: score = 1/(k + rank1) + 1/(k + rank2)
        """
        
        scores = {}
        
        # Score BM25 results
        for rank, result in enumerate(bm25_results):
            doc_id = result["id"]
            score = 1.0 / (k + rank + 1)
            
            if doc_id not in scores:
                scores[doc_id] = result.copy()
            
            scores[doc_id]["bm25_score"] = score
        
        # Score vector results
        for rank, result in enumerate(vector_results):
            doc_id = result["id"]
            score = 1.0 / (k + rank + 1)
            
            if doc_id not in scores:
                scores[doc_id] = result.copy()
            
            scores[doc_id]["vector_score"] = score
        
        # Combine scores
        for doc_id, result in scores.items():
            bm25 = result.get("bm25_score", 0)
            vector = result.get("vector_score", 0)
            result["score"] = bm25 + vector
        
        return list(scores.values())
```

#### Step 2.5: Reranking with Cross-Encoder
**File: `src/retrieval/reranker.py`**
```python
from typing import List, Dict
from sentence_transformers import CrossEncoder
import asyncio
import structlog

logger = structlog.get_logger(__name__)

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        self.model = CrossEncoder(model_name)
    
    async def rerank(
        self,
        query: str,
        documents: List[Dict],
        threshold: float = 0.7,
        top_k: int = 15
    ) -> List[Dict]:
        """Rerank documents using cross-encoder"""
        
        logger.info(
            "Reranking documents",
            query=query,
            input_count=len(documents),
            threshold=threshold
        )
        
        # Prepare pairs for cross-encoder
        pairs = [
            [query, doc.get("content", "")]
            for doc in documents
        ]
        
        # Get relevance scores
        scores = await asyncio.to_thread(
            self.model.predict,
            pairs,
            batch_size=32,
            show_progress_bar=False
        )
        
        # Add scores to documents
        for doc, score in zip(documents, scores):
            doc["reranker_score"] = float(score)
        
        # Filter by threshold
        filtered = [
            doc for doc in documents
            if doc["reranker_score"] >= threshold
        ]
        
        # Sort and return top-k
        reranked = sorted(
            filtered,
            key=lambda x: x["reranker_score"],
            reverse=True
        )[:top_k]
        
        logger.info(
            "Reranking complete",
            output_count=len(reranked),
            avg_score=sum(d["reranker_score"] for d in reranked) / len(reranked) if reranked else 0
        )
        
        return reranked
```

#### Step 2.6: Context Engineering
**File: `src/context_engineering/context_builder.py`**
```python
from typing import List, Dict
import tiktoken
from .compressor import ContextCompressor
import structlog

logger = structlog.get_logger(__name__)

class ContextBuilder:
    def __init__(self, max_tokens: int = 2000):
        self.max_tokens = max_tokens
        self.compressor = ContextCompressor()
        self.tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
    
    def build_context(
        self,
        query: str,
        documents: List[Dict],
        use_compression: bool = True
    ) -> str:
        """Build optimized context from documents"""
        
        logger.info(
            "Building context",
            doc_count=len(documents),
            max_tokens=self.max_tokens
        )
        
        # Extract passages
        passages = self._extract_passages(documents)
        
        # Apply lost-in-middle mitigation
        passages = self._reorder_passages(passages, query)
        
        # Build context within token budget
        context = self._build_within_budget(passages)
        
        # Optional: compress context
        if use_compression and self._estimate_tokens(context) > self.max_tokens * 0.8:
            context = asyncio.run(
                self.compressor.compress(context, max_tokens=self.max_tokens)
            )
        
        token_count = self._estimate_tokens(context)
        logger.info(
            "Context built",
            token_count=token_count,
            passage_count=len(passages)
        )
        
        return context
    
    def _extract_passages(self, documents: List[Dict]) -> List[str]:
        """Extract text passages from documents"""
        return [
            doc.get("content", "")
            for doc in documents
            if doc.get("content")
        ]
    
    def _reorder_passages(self, passages: List[str], query: str) -> List[str]:
        """
        Lost-in-Middle mitigation:
        Place most relevant in middle (not at start/end)
        """
        # Simple strategy: alternate placement
        reordered = []
        for i, passage in enumerate(passages):
            if i % 2 == 0:
                reordered.append(passage)
        for i, passage in enumerate(passages):
            if i % 2 == 1:
                reordered.append(passage)
        
        return reordered
    
    def _build_within_budget(self, passages: List[str]) -> str:
        """Build context respecting token budget"""
        
        context_parts = ["# Context\n"]
        current_tokens = 1
        
        for passage in passages:
            passage_tokens = len(self.tokenizer.encode(passage))
            
            if current_tokens + passage_tokens > self.max_tokens:
                break
            
            context_parts.append(f"\n{passage}\n")
            current_tokens += passage_tokens
        
        return "".join(context_parts)
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count"""
        return len(self.tokenizer.encode(text))
```

#### Step 2.7: Output Parser & Validator
**File: `src/generation/output_parser.py`**
```python
import json
from typing import Dict, Any
from pydantic import BaseModel, ValidationError
from src.models.response import RAGResponse
import structlog

logger = structlog.get_logger(__name__)

class OutputParser:
    def parse(self, response_text: str) -> RAGResponse:
        """Parse and validate LLM output"""
        
        try:
            # Extract JSON from response
            json_str = self._extract_json(response_text)
            data = json.loads(json_str)
            
            # Validate with Pydantic
            rag_response = RAGResponse(**data)
            
            logger.info(
                "Output parsed successfully",
                citations_count=len(rag_response.citations),
                confidence=rag_response.confidence_score
            )
            
            return rag_response
        
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error("Parse error", error=str(e))
            
            # Fallback: extract summary from text
            return RAGResponse(
                summary=response_text[:500],
                citations=[],
                confidence_score=0.0,
                sources=[]
            )
    
    def _extract_json(self, text: str) -> str:
        """Extract JSON block from text"""
        
        # Try markdown code block
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            return text[start:end].strip()
        
        # Try raw JSON
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            return text[start:end]
        except ValueError:
            raise ValueError("No JSON found in response")
```

**File: `src/models/response.py`**
```python
from pydantic import BaseModel, Field
from typing import List, Optional

class Citation(BaseModel):
    text: str
    source: str
    page: Optional[int] = None

class RAGResponse(BaseModel):
    summary: str = Field(..., description="Main answer")
    citations: List[Citation] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0, le=1)
    sources: List[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
```

#### Step 2.8: Semantic Cache
**File: `src/retrieval/cache.py`**
```python
import json
from typing import Optional, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np
import asyncio
import structlog

logger = structlog.get_logger(__name__)

class SemanticCache:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.95,
        cache_file: str = "data/cache.json"
    ):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.similarity_threshold = similarity_threshold
        self.cache_file = cache_file
        self.cache = self._load_cache()
    
    async def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Check cache for similar query"""
        
        query_embedding = await asyncio.to_thread(
            self.embedding_model.encode,
            query
        )
        
        for cached_entry in self.cache:
            cached_embedding = np.array(cached_entry["embedding"])
            
            # Calculate cosine similarity
            similarity = np.dot(
                query_embedding,
                cached_embedding
            ) / (
                np.linalg.norm(query_embedding) *
                np.linalg.norm(cached_embedding)
            )
            
            if similarity >= self.similarity_threshold:
                logger.info(
                    "Cache hit",
                    query=query,
                    similarity=float(similarity)
                )
                return cached_entry["response"]
        
        return None
    
    async def set(self, query: str, response: Dict[str, Any]):
        """Store query-response pair"""
        
        embedding = await asyncio.to_thread(
            self.embedding_model.encode,
            query
        )
        
        self.cache.append({
            "query": query,
            "embedding": embedding.tolist(),
            "response": response
        })
        
        # Persist to file
        self._save_cache()
        
        logger.info("Cache stored", query=query)
    
    def _load_cache(self) -> list:
        try:
            with open(self.cache_file) as f:
                return json.load(f)
        except FileNotFoundError:
            return []
    
    def _save_cache(self):
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f)
```

#### Step 2.9: Main RAG Pipeline Orchestrator
**File: `src/core/rag_pipeline.py`**
```python
import asyncio
import uuid
from typing import Dict, Any
from datetime import datetime
import structlog

from src.retrieval.cache import SemanticCache
from src.retrieval.query_rewriter import QueryRewriter
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.reranker import Reranker
from src.context_engineering.context_builder import ContextBuilder
from src.generation.ollama_client import OllamaClient
from src.generation.output_parser import OutputParser
from src.models.response import RAGResponse
from src.observability.metrics import Metrics

logger = structlog.get_logger(__name__)

class RAGPipeline:
    def __init__(self):
        self.cache = SemanticCache()
        self.rewriter = QueryRewriter()
        self.hybrid_search = HybridSearch()
        self.reranker = Reranker()
        self.context_builder = ContextBuilder()
        self.llm = OllamaClient()
        self.parser = OutputParser()
    
    async def query(self, user_query: str) -> RAGResponse:
        """End-to-end RAG pipeline"""
        
        query_id = str(uuid.uuid4())
        metrics = Metrics()
        
        logger.info("RAG query started", query_id=query_id, query=user_query)
        
        try:
            # Step 1: Check cache
            cached = await self.cache.get(user_query)
            if cached:
                metrics.log_cache_hit()
                return cached
            
            metrics.start_timer("query_rewrite")
            # Step 2: Rewrite query
            queries = await self.rewriter.rewrite_query(user_query)
            metrics.end_timer("query_rewrite")
            
            logger.info("Query rewritten", count=len(queries))
            
            metrics.start_timer("hybrid_search")
            # Step 3: Hybrid search (for each rewritten query)
            all_docs = []
            for q in queries:
                docs = await self.hybrid_search.search(q, k=30)
                all_docs.extend(docs)
            
            # Deduplicate
            seen = set()
            unique_docs = []
            for doc in all_docs:
                if doc["id"] not in seen:
                    seen.add(doc["id"])
                    unique_docs.append(doc)
            
            metrics.end_timer("hybrid_search")
            metrics.log_retrieval(len(unique_docs))
            
            logger.info("Documents retrieved", count=len(unique_docs))
            
            metrics.start_timer("reranking")
            # Step 4: Rerank
            reranked = await self.reranker.rerank(
                user_query,
                unique_docs[:50],  # Top 50 from search
                threshold=0.7,
                top_k=15
            )
            metrics.end_timer("reranking")
            
            logger.info("Documents reranked", count=len(reranked))
            
            metrics.start_timer("context_building")
            # Step 5: Build context
            context = self.context_builder.build_context(
                user_query,
                reranked,
                use_compression=True
            )
            metrics.end_timer("context_building")
            
            metrics.start_timer("generation")
            # Step 6: Generate response
            prompt = self._build_prompt(user_query, context)
            
            response_text = await self.llm.generate(
                model="mistral:7b",
                prompt=prompt,
                temperature=0.7,
                max_tokens=1000,
                stream=False
            )
            
            metrics.end_timer("generation")
            metrics.log_tokens(response_text)
            
            logger.info("Response generated", tokens=len(response_text.split()))
            
            metrics.start_timer("parsing")
            # Step 7: Parse output
            rag_response = self.parser.parse(response_text)
            rag_response.sources = [
                doc.get("source", "")
                for doc in reranked
            ]
            
            metrics.end_timer("parsing")
            
            # Step 8: Cache result
            await self.cache.set(user_query, rag_response.dict())
            
            metrics.finalize()
            logger.info(
                "RAG query complete",
                query_id=query_id,
                total_time_ms=metrics.total_time_ms,
                confidence=rag_response.confidence_score
            )
            
            return rag_response
        
        except Exception as e:
            logger.error("RAG pipeline error", query_id=query_id, error=str(e))
            metrics.log_error(str(e))
            raise
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build structured prompt for LLM"""
        
        return f"""You are a research assistant. Answer the question using ONLY the provided context.

CONTEXT:
{context}

QUESTION:
{query}

Provide your answer in the following JSON format:
{{
  "summary": "Your answer here",
  "citations": [
    {{"text": "quoted text from context", "source": "source name"}},
  ],
  "confidence_score": 0.0-1.0
}}

ANSWER:"""
```

### Phase 3: Testing & Validation (2-3 hours)

#### Step 3.1: Create Example Usage
**File: `examples/simple_example.py`**
```python
import asyncio
from src.core.rag_pipeline import RAGPipeline
import json

async def main():
    # Initialize pipeline
    rag = RAGPipeline()
    
    # Query
    query = "What are the best practices for API design?"
    
    print(f"\n📝 Query: {query}\n")
    
    response = await rag.query(query)
    
    print(f"✅ Summary:\n{response.summary}\n")
    print(f"📊 Confidence: {response.confidence_score}\n")
    
    if response.citations:
        print("📚 Citations:")
        for citation in response.citations:
            print(f"  - {citation.text} [{citation.source}]")
    
    print(f"\n📍 Sources: {', '.join(response.sources)}")

if __name__ == "__main__":
    asyncio.run(main())
```

#### Step 3.2: Run Indexing
**File: `scripts/index_documents.py`**
```bash
#!/usr/bin/env python3

import asyncio
from src.indexing.pipeline import IndexingPipeline

async def main():
    pipeline = IndexingPipeline()
    
    result = await pipeline.index_documents("data/documents/")
    
    print(f"\n✅ Indexing Complete:")
    print(f"  Documents: {result['documents_indexed']}")
    print(f"  Chunks: {result['chunks_created']}")
    print(f"  Embeddings: {result['embeddings_generated']}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 5. QUICK START CHECKLIST

### Prerequisites
- [ ] Python 3.10+
- [ ] Ollama running (`ollama serve`)
- [ ] Models downloaded (`mistral:7b`)

### Setup (30 mins)
- [ ] Create virtual environment
- [ ] Install dependencies
- [ ] Create `.env` file
- [ ] Setup config files

### Implementation (10-12 hours)
1. [ ] Document loaders (30 mins)
2. [ ] Embeddings & text splitting (1 hour)
3. [ ] BM25 indexing (1 hour)
4. [ ] Vector DB setup (1 hour)
5. [ ] Query rewriter (1 hour)
6. [ ] Hybrid search + RRF (1.5 hours)
7. [ ] Reranking (1 hour)
8. [ ] Context engineering (1.5 hours)
9. [ ] Output parsing (45 mins)
10. [ ] Caching layer (1 hour)
11. [ ] Main orchestrator (1 hour)
12. [ ] Testing & examples (1 hour)

### Validation
- [ ] Run indexing: `python scripts/index_documents.py`
- [ ] Run simple example: `python examples/simple_example.py`
- [ ] Check logs and metrics
- [ ] Benchmark latency

---

## 6. KEY CONCEPTS EXPLAINED

### Reciprocal Rank Fusion (RRF)
Combines multiple ranking signals into one score:
```
score = Σ(1 / (k + rank_i))

BM25 rank: 1 → score = 1/61
Vector rank: 1 → score = 1/61
Combined: 2/61 = 0.033
```

### Lost-in-Middle
Research shows LLMs focus on start/end of context. Solution:
- Most relevant passages: middle
- Supporting passages: start/end
- Ordered by importance descending

### HyDE (Hypothetical Document Embeddings)
Instead of directly embedding the query, generate a hypothetical answer then embed it. Often matches real documents better!

### Cross-Encoder Reranking
Unlike bi-encoders (query vs doc embeddings), cross-encoders see both together:
```
Input: [query, document]
Output: Relevance score (0-1)
Accuracy: Higher than bi-encoder ranking
```

### Semantic Caching
Cache based on similarity (>0.95), not exact match:
```
Query 1: "How does FastAPI work?"
Query 2: "Explain FastAPI"  ← Similar embedding, cache hit!
```

---

## 7. PERFORMANCE OPTIMIZATION TIPS

### For Local PC
1. **Batch processing**: Process 32 documents at once for embeddings
2. **Async operations**: Parallel BM25 + vector search
3. **Model quantization**: Use smaller models (7B instead of 13B)
4. **Streaming responses**: Don't wait for full generation
5. **Caching**: Semantic cache hits save 10-100x latency

### Monitoring
```bash
# Watch resource usage
watch -n 1 'nvidia-smi; echo "---"; ps aux | grep ollama'

# Check logs
tail -f logs/rag.log | grep "time_ms"
```

---

## 8. NEXT STEPS

### Phase 1: Extended Features
- [ ] API server (FastAPI)
- [ ] Web dashboard
- [ ] Multi-language support
- [ ] Document update tracking

### Phase 2: Advanced
- [ ] Fine-tune reranker on your data
- [ ] Add multi-hop reasoning
- [ ] Implement agent loop
- [ ] Add summarization

### Phase 3: Production
- [ ] Docker containerization
- [ ] Kubernetes deployment
- [ ] Monitoring & alerting
- [ ] Cost optimization

---

## SUMMARY

This RAG system demonstrates:
✅ Production-grade architecture  
✅ Hybrid search (BM25 + vector)  
✅ Advanced ranking & reranking  
✅ Context optimization  
✅ Semantic caching  
✅ Full observability  
✅ Structured outputs  
✅ Local-first design  

This is a **resume-worthy project** that showcases deep understanding of:
- Information retrieval
- Prompt engineering
- System design
- Production AI architecture

Ready to start building!
