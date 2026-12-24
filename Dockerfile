FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /service
RUN useradd --uid 10001 --create-home leaf
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt && pip check
COPY models/ml/cnn_s42_n100_all_lr0.001.pt models/ml/
COPY app/ app/
COPY migrations/ migrations/
COPY alembic.ini .
COPY examples/ examples/
COPY tests/ tests/
USER leaf
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000"]
