"""Settings shared by the web service, pipeline commands, and maintenance tools."""
from pydantic_settings import BaseSettings, SettingsConfigDict

from paper_atlas.paths import ROOT


class MongoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / "backend" / ".env",
                                      env_file_encoding="utf-8", extra="ignore")

    PAPER_PIPELINE_MONGO_URI: str = "mongodb://localhost:27017"
    PAPER_PIPELINE_DB: str = "paper_pipeline"
