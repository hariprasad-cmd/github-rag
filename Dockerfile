# Container for the GitHub Hybrid RAG Assistant (public read-only demo by default).
#   docker build -t github-rag .
#   docker run -p 5050:5050 -e DEMO_MODE=1 github-rag
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=5050 HF_HOME=/app/.hf DEMO_MODE=1

# CPU-only PyTorch keeps the image ~1 GB smaller than the default CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the embedding model in, so startup doesn't depend on downloading it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY . .
RUN chown -R user:user /app
USER user
EXPOSE 5050
CMD ["python", "app.py"]
