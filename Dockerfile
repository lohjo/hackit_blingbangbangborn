FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Dependencies first so a code change does not reinstall them. Every
# dependency ships a manylinux wheel, so no compiler is needed and a
# builder stage would save nothing.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

RUN useradd --create-home --uid 10001 neuposter \
    && mkdir -p /srv/app/generated \
    && chown -R neuposter /srv/app/generated
USER neuposter

# app/ is the working directory: main.py does `import config`.
WORKDIR /srv/app

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
