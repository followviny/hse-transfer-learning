from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError

from app.config import ROOT, Settings, database_url
from app.inference import Classifier
from app.routes import api, history
from app.schemas import Error


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings or Settings.from_env()
        app.state.classifier = Classifier()
        app.state.engine = engine or create_engine(database_url(), pool_pre_ping=True)
        try:
            yield
        finally:
            app.state.engine.dispose()

    app = FastAPI(
        title="Болезни растений", version="1.0", lifespan=lifespan,
        description="Для проверки фото откройте POST /forward. Для истории войдите через POST /auth/login и нажмите Authorize.",
        responses={
            400: {"model": Error, "description": "Некорректный запрос"},
            422: {"model": Error, "description": "Проверьте файл или параметры"},
            503: {"model": Error, "description": "Сервис временно недоступен"},
        },
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Do not echo submitted credentials or file contents in validation errors.
        error = exc.errors()[0]
        field = ".".join(map(str, error["loc"]))
        message = Error(detail=f"{field} | {error['msg']}")
        return JSONResponse(status_code=422, content=message.model_dump())

    @app.exception_handler(SQLAlchemyError)
    async def unavailable(request: Request, exc: SQLAlchemyError):
        message = Error(detail="Не удалось выполнить запрос к базе")
        return JSONResponse(status_code=503, content=message.model_dump())

    web = ROOT / "app" / "web"
    app.mount("/web", StaticFiles(directory=web), name="web")
    app.mount("/examples", StaticFiles(directory=ROOT / "examples"), name="examples")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(web / "index.html")

    app.include_router(api)
    app.include_router(history)
    return app
