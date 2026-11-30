FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=10000 \
    WARMUP_ON_STARTUP=1

WORKDIR /app

# CPU-only PyTorch keeps the image small.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the prebuilt indexes. Run `python ingest_sections.py` BEFORE building the image,
# so qdrant_data/ and index_meta.json match the models below.
COPY rag_pipeline.py guardrails.py semantic_cache.py api.py chunks.json bm25_index.pkl index_meta.json ./
COPY qdrant_data ./qdrant_data

# Download the models at build time so container start-up never waits on the network.
RUN python -c "from transformers import AutoTokenizer; from sentence_transformers import SentenceTransformer, CrossEncoder; AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5'); SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 10000

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
