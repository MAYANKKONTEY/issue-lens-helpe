# IssueLens - production image
# Build:  docker build -t issuelens .
# Run:    docker run --rm -p 8501:8501 -e GEMINI_API_KEY=... -e GITHUB_TOKEN=... issuelens
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    PORT=8501

WORKDIR /app

# Unprivileged user with its own writable home (Streamlit keeps small state in ~/.streamlit)
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + .streamlit/config.toml (.dockerignore strips tests, docs, secrets, etc.).
# Owned by root and read-only for the app user, so a compromised process cannot modify code.
COPY . .

USER app

EXPOSE 8501

# python:3.12-slim has no curl, so probe Streamlit's health endpoint with urllib
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request,sys; r=urllib.request.urlopen('http://localhost:%s/_stcore/health' % os.environ.get('PORT','8501'), timeout=4); sys.exit(0 if r.status==200 else 1)" || exit 1

# Run via sh so $PORT (set by Render / Railway / Cloud Run / HF Spaces) is honoured;
# exec replaces the shell so Streamlit receives SIGTERM directly.
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
