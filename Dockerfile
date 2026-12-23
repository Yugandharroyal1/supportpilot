# SupportPilot web app for Hugging Face Spaces (Docker SDK). CPU only, no LLM (extractive replies).
FROM python:3.11-slim

# Spaces runs containers as user 1000, so create that user and work in its home folder.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small, then the rest of the requirements.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model during the build so the first request is fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=user . .
EXPOSE 7860
CMD ["uvicorn", "supportpilot.api:app", "--host", "0.0.0.0", "--port", "7860"]
