# 1. Base Image

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim


# 2. Environment variables

ENV PYTHONDONTWRITEBYTECODE=1

ENV PYTHONUNBUFFERED=1


# 3. Working directory

WORKDIR /app


# 4. Install dependencies

COPY requirements-serving.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements-serving.txt


# 5. Copy application source code

COPY src/ ./src/


# 6. Create non-root user

RUN useradd --create-home appuser

USER appuser


# 7. Expose API port

EXPOSE 8000


# 8. Start FastAPI

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]