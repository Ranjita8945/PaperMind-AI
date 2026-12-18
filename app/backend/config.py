"""Application configuration using environment variables."""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self):
        self.backend_url = os.getenv("BACKEND_URL", "http://localhost:8000")
        self.frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173")

        self.database_path = os.getenv(
            "DATABASE_PATH", "data/research_paper.db"
        )
        self.upload_dir = os.getenv("UPLOAD_DIR", "data/papers")
        self.processed_dir = os.getenv("PROCESSED_DIR", "data/processed")

        self.cors_origins = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:8501,http://localhost:3000,http://localhost:5173",
        ).split(",")

        self.llm_provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
        self.llm_model = os.getenv("LLM_MODEL", "mock-model")
        self.llm_api_key = os.getenv("LLM_API_KEY", "")

        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv(
            "GROQ_MODEL", "openai/gpt-oss-20b"
        )


settings = Settings()