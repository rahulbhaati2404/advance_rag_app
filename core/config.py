from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    APP_NAME: str = "ADVANCED RAG APP"
    APP_VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    # Ollama
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_TIMEOUT: int = 300
    GENERATION_MODEL: str = "mistral:7b"
    
    # Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CLASSIFIER_MODEL: str = "cross-encoder/nli-MiniLM2-L6-H768"
    HALLUCINATION_MODEL: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    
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

    # Logging
    LOG_LEVEL: str = "INFO"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_DEFAULT_MODEL: str = "mistral"
    OLLAMA_LIGHT_MODEL: str = "llama3.2:1b"

    # HuggingFace Models
    HF_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    HF_RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    HF_HALLUCINATION_MODEL: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    HF_CLASSIFIER_MODEL: str = "cross-encoder/nli-MiniLM2-L6-H768"

    # Model Runtime
    MODEL_TIMEOUT: int = 120
    MODEL_MAX_RETRIES: int = 3

    # Vector Store
    VECTOR_STORE: str = "chroma"
    CHROMA_PERSIST_DIR: str = "./data/vectorstore"
    CHROMA_COLLECTION_NAME: str = "industry_documents"
    VECTOR_STORE_BATCH_SIZE: int = 100

    # Document Processing
    DOCUMENT_SOURCE_PATH: str = "./data/raw"
    PROCESSED_DOCS_PATH: str = "./data/processed/chunks"
    EMBEDDED_DOCS_PATH: str = "./data/processed/embeddings"
    CHUNK_SIZE: int = 1200
    CHUNK_OVERLAP: int = 300
    EMBEDDING_BATCH_SIZE: int = 32

    # Retrieval
    TOP_K_RETRIEVAL: int = 5
    RERANK_TOP_K: int = 3

    # Cache
    CACHE_ENABLED: bool = True
    CACHE_TTL_SECONDS: int = 3600
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_BACKEND: str = "memory"

    # Input Validation
    MAX_INPUT_TOKENS: int = 10000
    ENABLE_PROMPT_INJECTION_DETECTION: bool = True
    ENABLE_PII_MASKING: bool = True
    ENABLE_TOXICITY_FILTER: bool = True

    # Hallucination Detection
    HALLUCINATION_THRESHOLD: float = 0.75
    MAX_REGENERATION_ATTEMPTS: int = 2

    # Memory & Conversation
    SESSION_TTL_MINUTES: int = 60
    MEMORY_WINDOW_SIZE: int = 6
    MAX_MEMORY_TOKENS: int = 1500
    ENABLE_CONVERSATION_SUMMARY: bool = True

    # LangChain / Observability
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "smart-rag-platform"

    STOCK_FILE_PATH: str = "./data/stocks/EQUITY_L.csv"

    RERANK_THRESHOLD: float = 0.7

settings = Settings()