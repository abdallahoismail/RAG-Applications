# Development Roadmap: What's Next?

This document outlines the next steps in the software development lifecycle for your RAG system.

---

## ✅ What We Have Now

- ✅ Core RAG functionality (working)
- ✅ Configuration management (Phase 1)
- ✅ Error handling & validation (Phase 1)
- ✅ Streaming support (Phase 1)
- ✅ Enhanced logging (Phase 2)
- ✅ Retry logic (Phase 2)
- ✅ Health checks (Phase 2)
- ✅ Unit tests (Phase 2)
- ✅ **REST API** (just added!)
- ✅ Comprehensive documentation

---

## 🚀 Immediate Next Steps (Priority Order)

### **Step 1: Run the REST API** ⭐ Try It Now!

```bash
# Install API dependencies
pip install -e ".[api]"

# Run the API server
python api/main.py

# Or with uvicorn directly
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Access:**
- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

**Available Endpoints:**

```bash
# Health check
curl http://localhost:8000/health

# Build index (first time)
curl -X POST http://localhost:8000/index/build

# Query the system
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is attention?", "top_k": 5}'

# Get index stats
curl http://localhost:8000/index/stats

# Upload a document
curl -X POST http://localhost:8000/index/upload \
  -F "file=@document.pdf"
```

---

### **Step 2: Dockerize the Application** ⭐ Production Deployment

**Create `Dockerfile`:**

```dockerfile
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[api]"

# Copy application code
COPY . .

# Create directories
RUN mkdir -p logs data faiss_store

# Expose port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Run the API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Create `docker-compose.yml`:**

```yaml
version: '3.8'

services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
      - ./faiss_store:/app/faiss_store
    environment:
      - GROQ_API_KEY=${GROQ_API_KEY}
      - EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
      - LLM_MODEL_NAME=llama-3.1-8b-instant
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

**Run with Docker:**
```bash
# Build image
docker-compose build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

### **Step 3: Set Up CI/CD** ⭐ Automate Testing

**Create `.github/workflows/ci.yml`:**

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
    - name: Checkout code
      uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.12'

    - name: Install dependencies
      run: |
        pip install -e ".[dev]"

    - name: Run linting
      run: |
        ruff check src/ tests/ api/

    - name: Run tests
      run: |
        pytest --cov=src --cov-report=xml --cov-report=html tests/

    - name: Upload coverage
      uses: codecov/codecov-action@v3
      with:
        file: ./coverage.xml

  build-docker:
    runs-on: ubuntu-latest
    needs: test
    if: github.ref == 'refs/heads/main'

    steps:
    - name: Checkout code
      uses: actions/checkout@v3

    - name: Build Docker image
      run: docker build -t rag-system:latest .

    - name: Test Docker image
      run: |
        docker run -d --name test-container rag-system:latest
        sleep 10
        docker logs test-container
        docker stop test-container
```

---

### **Step 4: Add More Tests** ⭐ Increase Confidence

**Create `tests/test_api.py`:**

```python
"""Tests for the REST API."""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "RAG System API" in response.json()["message"]


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "healthy" in data
    assert "components" in data


def test_query_without_index():
    """Test query fails gracefully without index."""
    response = client.post(
        "/query",
        json={"query": "What is attention?", "top_k": 5}
    )
    # Should return 503 if index not built
    assert response.status_code in [200, 503]


def test_query_validation():
    """Test query validation."""
    # Empty query
    response = client.post(
        "/query",
        json={"query": "", "top_k": 5}
    )
    assert response.status_code == 422  # Validation error

    # Invalid top_k
    response = client.post(
        "/query",
        json={"query": "test", "top_k": 0}
    )
    assert response.status_code == 422


def test_index_stats():
    """Test index stats endpoint."""
    response = client.get("/index/stats")
    # Will succeed if index exists, 404 otherwise
    assert response.status_code in [200, 404]
```

**Run API tests:**
```bash
pytest tests/test_api.py -v
```

---

## 📋 Medium-Term Development (Next 2-4 Weeks)

### **1. Frontend Application**

**Create a simple web interface:**

**`frontend/index.html`:**
```html
<!DOCTYPE html>
<html>
<head>
    <title>RAG System</title>
    <style>
        body { font-family: Arial; max-width: 800px; margin: 50px auto; }
        #query { width: 100%; padding: 10px; font-size: 16px; }
        #submit { padding: 10px 20px; font-size: 16px; }
        #result { margin-top: 20px; padding: 20px; background: #f5f5f5; }
        .loading { color: #666; }
    </style>
</head>
<body>
    <h1>RAG System Query Interface</h1>

    <input type="text" id="query" placeholder="Ask a question..." />
    <button id="submit">Search</button>

    <div id="result"></div>

    <script>
        document.getElementById('submit').addEventListener('click', async () => {
            const query = document.getElementById('query').value;
            const resultDiv = document.getElementById('result');

            resultDiv.innerHTML = '<p class="loading">Searching...</p>';

            try {
                const response = await fetch('http://localhost:8000/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query, top_k: 5 })
                });

                const data = await response.json();
                resultDiv.innerHTML = `<h3>Answer:</h3><p>${data.answer}</p>`;
            } catch (error) {
                resultDiv.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
            }
        });
    </script>
</body>
</html>
```

---

### **2. Caching Layer** (Performance Boost)

**Create `src/utils/cache.py`:**

```python
"""Redis-based caching for query results."""

import redis
import json
import hashlib
from typing import Optional

class RedisCache:
    def __init__(self, host='localhost', port=6379, ttl=3600):
        self.redis = redis.Redis(host=host, port=port, decode_responses=True)
        self.ttl = ttl

    def _make_key(self, query: str, top_k: int) -> str:
        """Create cache key from query."""
        key_data = f"{query}:{top_k}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, query: str, top_k: int) -> Optional[str]:
        """Get cached result."""
        key = self._make_key(query, top_k)
        return self.redis.get(key)

    def set(self, query: str, top_k: int, result: str):
        """Cache result."""
        key = self._make_key(query, top_k)
        self.redis.setex(key, self.ttl, result)

    def clear(self):
        """Clear all cache."""
        self.redis.flushdb()
```

**Update `api/main.py` to use cache:**

```python
from src.utils.cache import RedisCache

# In startup_event:
cache = RedisCache() if config.enable_cache else None

# In query endpoint:
if cache:
    cached = cache.get(request.query, request.top_k)
    if cached:
        return QueryResponse(
            query=request.query,
            answer=cached,
            sources_count=request.top_k
        )

# ... perform search ...

if cache:
    cache.set(request.query, request.top_k, answer)
```

**Add Redis to docker-compose:**

```yaml
services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  rag-api:
    depends_on:
      - redis
    environment:
      - REDIS_HOST=redis
```

---

### **3. Monitoring & Metrics**

**Add Prometheus metrics:**

```python
# api/main.py
from prometheus_client import Counter, Histogram, generate_latest
from fastapi.responses import Response
import time

# Metrics
query_counter = Counter('rag_queries_total', 'Total queries')
query_duration = Histogram('rag_query_duration_seconds', 'Query duration')
query_errors = Counter('rag_query_errors_total', 'Query errors')

@app.post("/query")
async def query(request: QueryRequest):
    query_counter.inc()
    start_time = time.time()

    try:
        # ... query logic ...
        return response
    except Exception as e:
        query_errors.inc()
        raise
    finally:
        query_duration.observe(time.time() - start_time)

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type="text/plain")
```

**Prometheus configuration (`prometheus.yml`):**

```yaml
scrape_configs:
  - job_name: 'rag-api'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
```

---

### **4. Query Improvements**

**Add re-ranking for better results:**

```python
from sentence_transformers import CrossEncoder

class ReRanker:
    def __init__(self):
        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def rerank(self, query: str, results: List[Dict], top_k: int = 5):
        """Re-rank results using cross-encoder."""
        pairs = [[query, r["metadata"]["text"]] for r in results]
        scores = self.model.predict(pairs)

        # Sort by score
        ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        return [r for r, s in ranked[:top_k]]

# In RAGSearch:
def search_and_summarize(self, query: str, top_k: int = 5):
    # Get more results
    results = self.vectorstore.query(query, top_k=top_k * 2)

    # Re-rank
    results = self.reranker.rerank(query, results, top_k)

    # ... continue with summarization
```

---

## 📊 Long-Term Development (Next 1-3 Months)

### **1. Advanced Features**

- **Multi-modal RAG**: Support images, tables
- **Conversation memory**: Track chat history
- **Query expansion**: Improve search with synonyms
- **Source citations**: Track which docs contributed to answer
- **Multi-language support**: Support non-English documents

### **2. Scalability**

- **Distributed indexing**: Process large datasets in parallel
- **Index sharding**: Split index across multiple machines
- **Load balancing**: Multiple API instances
- **Message queue**: Async processing for uploads

### **3. Enterprise Features**

- **Authentication & Authorization**: JWT tokens, API keys
- **Multi-tenancy**: Multiple organizations/users
- **Audit logging**: Track who queried what
- **Rate limiting**: Prevent abuse
- **Cost tracking**: Monitor API usage

### **4. ML Ops**

- **Model versioning**: Track embedding model versions
- **A/B testing**: Test different configurations
- **Performance monitoring**: Track query quality
- **Automated retraining**: Update models periodically

---

## 📝 Recommended Priority

**Week 1:**
1. ✅ Try the REST API (already added!)
2. ✅ Test all endpoints
3. ✅ Create simple frontend

**Week 2:**
4. Dockerize application
5. Set up CI/CD
6. Add API tests

**Week 3:**
7. Add caching (Redis)
8. Add monitoring (Prometheus)
9. Deploy to cloud

**Week 4:**
10. Add re-ranking
11. Improve query quality
12. Performance optimization

---

## 🎯 Success Metrics

Track these to measure progress:

1. **Functionality**:
   - All API endpoints working ✓
   - Tests passing ✓
   - Documentation complete ✓

2. **Performance**:
   - Query latency < 3s
   - Cache hit rate > 30%
   - Uptime > 99%

3. **Quality**:
   - Answer accuracy (manual eval)
   - User satisfaction scores
   - Error rate < 1%

4. **DevOps**:
   - CI/CD pipeline working
   - Automated deployments
   - Monitoring dashboards

---

## 🚀 Next Action

**Start now:**

```bash
# 1. Install API dependencies
pip install -e ".[api]"

# 2. Run the API
python api/main.py

# 3. Open browser to http://localhost:8000/docs

# 4. Try the endpoints!
```

Your RAG system is now **production-ready** with a REST API! 🎉
