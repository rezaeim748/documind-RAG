from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DocuMind — AI Document & Knowledge Assistant"
    db_path: str = str(Path(__file__).resolve().parent.parent / "data" / "documind.db")
    chunk_size: int = 520
    chunk_overlap: int = 80
    top_k_default: int = 4

    # LLM provider: "extractive" (offline default), "ollama" (free local), "gemini" (free tier), "groq" (free tier), or "openai"
    llm_provider: str = "extractive"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
