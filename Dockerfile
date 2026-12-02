# Container image for running the Streamlit app on Cloudflare Containers (see cloudflare/README.md).
# It also runs anywhere Docker does: docker build -t backtester . && docker run -p 8080:8080 -e APP_PASSWORD=... backtester
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN chmod +x docker/entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["docker/entrypoint.sh"]
