from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.schemas import Login, Token

bearer = HTTPBearer(
    auto_error=False, bearerFormat="JWT",
    description="Скопируйте access_token из POST /auth/login и вставьте без префикса Bearer.",
)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def unauthorized(message: str) -> HTTPException:
    return HTTPException(401, message, headers={"WWW-Authenticate": "Bearer"})


def issue_token(login: Login, settings: Settings) -> Token:
    password_ok = compare_digest(
        login.password.get_secret_value().encode(), settings.password.get_secret_value().encode()
    )
    if not password_ok or login.username != settings.username:
        raise unauthorized("Неверный логин или пароль")
    now = datetime.now(timezone.utc)
    claims = {
        "sub": settings.username, "role": "admin", "iat": now,
        "exp": now + timedelta(minutes=settings.minutes),
    }
    encoded = jwt.encode(claims, settings.secret.get_secret_value(), algorithm="HS256")
    return Token(access_token=encoded, expires_in=settings.minutes * 60)


def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if credentials is None:
        raise unauthorized("Нужен токен")
    try:
        claims = jwt.decode(
            credentials.credentials, settings.secret.get_secret_value(),
            algorithms=["HS256"], options={"require": ["sub", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized("Токен недействителен или истек") from exc
    if claims["sub"] != settings.username:
        raise unauthorized("Пользователь не найден")
    if claims.get("role") != "admin":
        raise HTTPException(403, "Нужны права администратора")
    return claims["sub"]
