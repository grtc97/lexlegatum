# LexLegatum on Google Cloud Run. No secrets are copied into the image.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    PORT=8080

WORKDIR /app

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY app.py ./
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY backend ./backend
COPY frontend ./frontend
COPY data ./data

RUN useradd --system --no-create-home appuser
USER appuser

EXPOSE 8080

# Shell form with exec so Cloud Run's $PORT is used and stop signals reach Streamlit.
CMD exec streamlit run app.py \
    --server.port="$PORT" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.fileWatcherType=none \
    --browser.gatherUsageStats=false
