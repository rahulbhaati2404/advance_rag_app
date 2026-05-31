from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from core.config import settings
from core.logger import logger
from api.ingest_api import router as ingest_router
from api.query_api import router as query_router

import os
import sys

from dotenv import load_dotenv
import os

load_dotenv() 
token = os.getenv("HF_TOKEN")

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

app.include_router(ingest_router, prefix=settings.API_V1_STR, tags=["Ingestion"])
app.include_router(query_router, prefix=settings.API_V1_STR, tags=["Query"])

@app.get("/")
async def redirect_to_swagger():
    """Automatically redirect the root URL to the Swagger documentation page."""
    return RedirectResponse(url="/docs")

@app.on_event("startup")
async def startup_event() -> None:
    logger.info("LOCAL AI Agent Engine starting...")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    logger.info("Shutting down LOCAL AI Agent Engine...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
