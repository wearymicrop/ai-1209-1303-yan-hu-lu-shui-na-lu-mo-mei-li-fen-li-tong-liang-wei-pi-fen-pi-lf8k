FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv/brine/src \
    BRINE_STATE_DB=/tmp/brine_flux.sqlite3

WORKDIR /srv/brine

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

CMD ["python3", "-m", "brine_flux.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
