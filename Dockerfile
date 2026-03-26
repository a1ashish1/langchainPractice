# ============================================================
# LangChain Knowledge Assistant — Docker Configuration
# ============================================================
# Build:  docker build -t knowledge-assistant .
# Run:    docker run -p 8000:8000 --env-file .env knowledge-assistant
# ============================================================

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for unstructured and PDF parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (for Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

EXPOSE 8000

# Run with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
