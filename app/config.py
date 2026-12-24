import os
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import URL

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/ml/cnn_s42_n100_all_lr0.001.pt"


def database_url() -> URL:
    return URL.create(
        "postgresql+psycopg", host="db", username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"], database=os.environ["POSTGRES_DB"],
    )


class Settings(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: SecretStr = Field(min_length=12, max_length=256)
    secret: SecretStr = Field(min_length=32)
    minutes: int = Field(default=30, ge=1, le=1440)

    @classmethod
    def from_env(cls):
        return cls(
            username=os.environ["ADMIN_USERNAME"],
            password=SecretStr(os.environ["ADMIN_PASSWORD"]),
            secret=SecretStr(os.environ["JWT_SECRET"]),
            minutes=int(os.getenv("TOKEN_MINUTES", "30")),
        )
