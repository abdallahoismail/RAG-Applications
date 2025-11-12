"""Tests for the REST API."""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert data["message"] == "RAG System API"
    assert data["version"] == "0.2.0"
    assert data["docs"] == "/docs"
    assert data["health"] == "/health"


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "healthy" in data
    assert "components" in data
    assert "message" in data
    assert "details" in data
    assert isinstance(data["healthy"], bool)
    assert isinstance(data["components"], dict)


def test_query_validation_empty_query():
    """Test query validation with empty query."""
    response = client.post(
        "/query",
        json={"query": "", "top_k": 5}
    )
    assert response.status_code == 422  # Validation error


def test_query_validation_query_too_long():
    """Test query validation with too long query."""
    long_query = "a" * 1001  # Max is 1000
    response = client.post(
        "/query",
        json={"query": long_query, "top_k": 5}
    )
    assert response.status_code == 422  # Validation error


def test_query_validation_invalid_top_k_zero():
    """Test query validation with invalid top_k (zero)."""
    response = client.post(
        "/query",
        json={"query": "test", "top_k": 0}
    )
    assert response.status_code == 422  # Validation error


def test_query_validation_invalid_top_k_too_large():
    """Test query validation with invalid top_k (too large)."""
    response = client.post(
        "/query",
        json={"query": "test", "top_k": 21}  # Max is 20
    )
    assert response.status_code == 422  # Validation error


def test_query_validation_valid_request():
    """Test query with valid request format."""
    response = client.post(
        "/query",
        json={"query": "What is attention?", "top_k": 5}
    )
    # Will succeed if index exists, 503 otherwise
    assert response.status_code in [200, 503]

    if response.status_code == 200:
        data = response.json()
        assert "query" in data
        assert "answer" in data
        assert "sources_count" in data
        assert data["query"] == "What is attention?"


def test_query_without_index():
    """Test query fails gracefully without index."""
    response = client.post(
        "/query",
        json={"query": "What is attention?", "top_k": 5}
    )
    # Should return 503 if index not built, or 200 if it exists
    assert response.status_code in [200, 503]

    if response.status_code == 503:
        data = response.json()
        assert "detail" in data


def test_index_stats():
    """Test index stats endpoint."""
    response = client.get("/index/stats")
    # Will succeed if index exists, 404 otherwise
    assert response.status_code in [200, 404]

    if response.status_code == 200:
        data = response.json()
        assert "total_vectors" in data
        assert "total_documents" in data
        assert "persist_dir" in data
        assert "embedding_dimension" in data
        assert "model_name" in data


def test_index_stats_without_index():
    """Test index stats fails gracefully without index."""
    response = client.get("/index/stats")
    assert response.status_code in [200, 404]

    if response.status_code == 404:
        data = response.json()
        assert "detail" in data


def test_openapi_schema():
    """Test OpenAPI schema is accessible."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    data = response.json()
    assert "openapi" in data
    assert "info" in data
    assert data["info"]["title"] == "RAG System API"
    assert data["info"]["version"] == "0.2.0"


def test_docs_endpoint():
    """Test docs endpoint is accessible."""
    response = client.get("/docs")
    assert response.status_code == 200


def test_redoc_endpoint():
    """Test redoc endpoint is accessible."""
    response = client.get("/redoc")
    assert response.status_code == 200


def test_cors_headers():
    """Test CORS headers are set correctly."""
    response = client.options("/")
    assert "access-control-allow-origin" in response.headers
    assert response.headers["access-control-allow-origin"] == "*"
