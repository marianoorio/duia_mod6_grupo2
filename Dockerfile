FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install CPU-only PyTorch first to avoid ~3GB of unused NVIDIA CUDA libraries
RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch && \
    uv pip install --system --no-cache -e . pytest

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["sh", "-c", "ls -d data/raw/raw-*/ >/dev/null 2>&1 || python data/generate_data.py unzip; [ -d data/processed/chroma_db ] || python -m preconsulta.rag_service; exec streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true"]
