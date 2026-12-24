from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=100, examples=["admin"])
    password: SecretStr = Field(min_length=1, max_length=256)


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Срок действия в секундах")


class Info(BaseModel):
    description: str
    model: str
    model_version: str
    classes: int


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    database: Literal["ready"] = "ready"
    model: Literal["ready"] = "ready"


class Result(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    plant: str
    condition: str
    confidence: float = Field(ge=0, le=1, description="Максимальный выход softmax")
    model_version: str
    inference_ms: float = Field(ge=0, description="Подготовка фото и запуск сети, мс")


class Deleted(BaseModel):
    deleted: int = Field(ge=0)


class Error(BaseModel):
    detail: str
