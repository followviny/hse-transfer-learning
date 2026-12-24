from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Request, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import database as db
from app.auth import get_settings, issue_token, require_admin
from app.config import Settings
from app.inference import MAX_BYTES, Classifier, InvalidImage
from app.schemas import Deleted, Error, Health, Info, Login, Result, Token

SessionDep = Annotated[Session, Depends(db.get_session)]
RecordId = Annotated[int, Path(ge=1, le=2147483647)]
api = APIRouter()
history = APIRouter(
    prefix="/history", tags=["История"], dependencies=[Depends(require_admin)],
    responses={
        401: {"model": Error, "description": "Нужен действующий JWT"},
        403: {"model": Error, "description": "Недостаточно прав"},
    },
)
NOT_FOUND = {404: {"model": Error, "description": "Записи нет"}}


def get_model(request: Request) -> Classifier:
    return request.app.state.classifier


ModelDep = Annotated[Classifier, Depends(get_model)]


@api.get("/info", summary="Что делает сервис", tags=["Сервис"])
def info(model: ModelDep) -> Info:
    return Info(
        description="Определяет культуру и состояние листа по фото. Учебная модель PlantVillage.",
        model="SmallCNN", model_version=model.version, classes=len(model.classes),
    )


@api.get("/health", summary="Готовы ли модель и база", tags=["Сервис"])
def health(session: SessionDep, model: ModelDep) -> Health:
    session.execute(select(db.Prediction.id).limit(1))
    if model.model.training or not model.classes:
        raise HTTPException(503, "Модель не готова")
    return Health()


@api.post("/auth/login", summary="Получить токен для истории", tags=["Вход"],
          responses={401: {"model": Error, "description": "Неверные данные для входа"}})
def login(data: Login, settings: Annotated[Settings, Depends(get_settings)]) -> Token:
    return issue_token(data, settings)


@api.post(
    "/forward", response_model=Result, tags=["Фото"], summary="Загрузить фото листа",
    responses={413: {"model": Error, "description": "Файл больше 10 МиБ"}},
)
def forward(file: Annotated[UploadFile, File(description="JPEG или PNG, до 10 МиБ и 20 Мп")],
            model: ModelDep, session: SessionDep):
    """Результат записывается в историю. Сам файл в базе не хранится."""
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Файл больше 10 МиБ")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Файл больше 10 МиБ")
    try:
        prediction = model.predict(data)
    except InvalidImage as exc:
        raise HTTPException(422, "Загрузите одиночное фото JPEG или PNG до 20 Мп") from exc
    return db.save(session, prediction)


@history.get("", response_model=list[Result], summary="Посмотреть историю")
def list_history(
    session: SessionDep,
    plant: Annotated[str | None, Query(min_length=1, max_length=80)] = None,
    condition: Annotated[str | None, Query(min_length=1, max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=9223372036854775807)] = 0,
):
    """Сначала выбираем совпадения без учета регистра. Новые записи идут первыми."""
    return db.history(session, plant, condition, limit, offset)


@history.get("/{prediction_id}", response_model=Result, responses=NOT_FOUND,
             summary="Найти запись по номеру")
def get_record(prediction_id: RecordId, session: SessionDep):
    record = session.get(db.Prediction, prediction_id)
    if record is None:
        raise HTTPException(404, "Запись не найдена")
    return record


@history.delete("/{prediction_id}", responses=NOT_FOUND, summary="Удалить одну запись")
def delete_record(prediction_id: RecordId, session: SessionDep) -> Deleted:
    if not db.remove(session, prediction_id):
        raise HTTPException(404, "Запись не найдена")
    return Deleted(deleted=1)


@history.delete("", summary="Удалить всю историю")
def clear_history(session: SessionDep) -> Deleted:
    return Deleted(deleted=db.remove(session))
