from collections.abc import Iterator, Sequence
from datetime import datetime

from fastapi import Request
from sqlalchemy import DateTime, String, delete, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    plant: Mapped[str] = mapped_column(String(80), index=True)
    condition: Mapped[str] = mapped_column(String(120))
    confidence: Mapped[float]
    model_version: Mapped[str] = mapped_column(String(100))
    inference_ms: Mapped[float]


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session


def save(session: Session, prediction: Prediction) -> Prediction:
    session.add(prediction)
    session.commit()
    return prediction


def history(session: Session, plant: str | None, condition: str | None,
            limit: int, offset: int) -> Sequence[Prediction]:
    query = select(Prediction)
    if plant:
        query = query.where(func.lower(Prediction.plant) == plant.lower())
    if condition:
        query = query.where(func.lower(Prediction.condition) == condition.lower())
    query = query.order_by(Prediction.id.desc()).offset(offset).limit(limit)
    return session.scalars(query).all()


def remove(session: Session, prediction_id: int | None = None) -> int:
    query = delete(Prediction)
    if prediction_id is not None:
        query = query.where(Prediction.id == prediction_id)
    count = session.execute(query).rowcount
    session.commit()
    return count
