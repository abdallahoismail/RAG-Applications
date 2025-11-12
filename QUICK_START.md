# Quick Start Guide - Phase 1 Improvements

## TL;DR

Phase 1 is complete. **Nothing is broken.** Your code works exactly as before, but now it's more robust and scalable.

---

## What Changed?

### For Existing Users: NOTHING (Backward Compatible)
Your existing code continues to work:
```python
loader = DataLoader("data")
chunker = DocumentChunker()
# Everything works as before
```

### For New Features: A LOT
You now have access to:
- Configuration management
- Better error handling
- Streaming for large datasets
- Input validation

---

## Quick Examples

### 1. Use Configuration (Recommended)

**Before:**
```python
chunker = DocumentChunker(1000, 200)
embedding_manager = EmbeddingManager("all-MiniLM-L6-v2")
```

**After:**
```python
from src.config import AppConfig, ChunkerConfig

config = AppConfig(
    chunker=ChunkerConfig(chunk_size=1000, chunk_overlap=200)
)
chunker = DocumentChunker(
    chunk_size=config.chunker.chunk_size,
    chunk_overlap=config.chunker.chunk_overlap
)
```

---

### 2. Handle Large Datasets

**Before:**
```python
loader = DataLoader("data")
all_docs = loader.load_documents()  # Loads everything into RAM
```

**After:**
```python
loader = DataLoader("data")

# Option 1: Stream in batches
for batch in loader.load_documents_streaming(batch_size=100):
    process(batch)

# Option 2: Build index incrementally
stream = loader.load_documents_streaming(batch_size=100)
vector_store.build_from_documents_streaming(stream)
```

---

### 3. Better Error Handling

**Before:**
```python
try:
    loader = DataLoader("data")
    docs = loader.load_documents()
except Exception as e:  # Generic
    print(f"Something failed: {e}")
```

**After:**
```python
from src.exceptions import DocumentLoadError, ValidationError

try:
    loader = DataLoader("data")
    docs = loader.load_documents()
except DocumentLoadError as e:
    print(f"Failed to load {e.file_path}: {e.original_error}")
except ValidationError as e:
    print(f"Invalid input: {e}")
```

---

## New Features You Can Use

### 1. Configuration System
```python
from src.config import AppConfig

# Get default config
config = AppConfig()

# View config as dict
print(config.to_dict())

# Customize specific parts
config.chunker.chunk_size = 2000
config.log_level = "DEBUG"
```

### 2. Streaming Support
```python
# For datasets larger than RAM
loader = DataLoader("data")
for batch in loader.load_documents_streaming(batch_size=50):
    # Process 50 docs at a time
    print(f"Processing {len(batch)} documents")
```

### 3. Validation
```python
from src.chunker import DocumentChunker
from src.exceptions import ValidationError

try:
    # This will fail validation
    chunker = DocumentChunker(chunk_size=-1)
except ValidationError as e:
    print(f"Invalid config: {e}")
    # Output: chunk_size must be positive, got -1
```

---

## Running Your App

### Option 1: Use as-is (no changes needed)
```bash
python app.py
```

### Option 2: Customize configuration
Edit `app.py` and modify the config section:
```python
config = AppConfig(
    chunker=ChunkerConfig(chunk_size=2000, chunk_overlap=400),
    log_level="DEBUG"
)
```

---

## Exception Types

Use specific exceptions for better error handling:

| Exception | Use Case |
|-----------|----------|
| `ValidationError` | Invalid input parameters |
| `DocumentLoadError` | File loading failures |
| `ChunkingError` | Document chunking issues |
| `EmbeddingError` | Embedding creation failures |
| `VectorStoreError` | Index operations failures |
| `QueryError` | Search/query failures |
| `LLMError` | LLM API failures |

---

## Common Patterns

### Pattern 1: Fail-safe Loading
```python
loader = DataLoader("data", fail_on_error=False)
docs = loader.load_documents()
# Continues even if some files fail
```

### Pattern 2: Strict Loading
```python
loader = DataLoader("data", fail_on_error=True)
try:
    docs = loader.load_documents()
except DocumentLoadError as e:
    print(f"Critical: {e}")
    sys.exit(1)
```

### Pattern 3: Streaming Build
```python
loader = DataLoader("data")
vector_store = FaissVectorStore()

# Stream and build incrementally
stream = loader.load_documents_streaming(batch_size=100)
vector_store.build_from_documents_streaming(
    stream,
    save_interval=5  # Save every 5 batches
)
```

---

## Configuration Presets

### Development (verbose logging)
```python
config = AppConfig(
    chunker=ChunkerConfig(chunk_size=500),
    log_level="DEBUG"
)
```

### Production (optimized)
```python
config = AppConfig(
    chunker=ChunkerConfig(chunk_size=2000, chunk_overlap=400),
    embedding=EmbeddingConfig(batch_size=64, show_progress=False),
    log_level="WARNING"
)
```

### Large Dataset (streaming)
```python
# Use streaming functions instead of loading all at once
loader = DataLoader("data")
stream = loader.load_documents_streaming(batch_size=200)
vector_store.build_from_documents_streaming(stream, save_interval=10)
```

---

## Testing

Test that everything works:

```bash
# Test imports
python -c "from src.config import AppConfig; print('✓ Works')"

# Test configuration
python -c "from src.config import AppConfig; c=AppConfig(); print(c.to_dict())"

# Test validation
python -c "from src.chunker import DocumentChunker; c=DocumentChunker(); print('✓ Works')"

# Test app
python app.py
```

---

## FAQ

**Q: Do I need to change my existing code?**
A: No! Everything is backward compatible.

**Q: Should I migrate to the config system?**
A: Recommended but optional. It makes your code more maintainable.

**Q: When should I use streaming?**
A: When you have many documents or limited RAM.

**Q: Are there performance impacts?**
A: Validation overhead is negligible. Streaming can actually improve performance for large datasets.

**Q: What if I encounter an error?**
A: Error messages now include context (file paths, model names, etc.) to help debugging.

---

## Next Steps

1. ✅ Run `python app.py` to verify everything works
2. ✅ Try customizing config in `app.py`
3. ✅ Use streaming if you have large datasets
4. ✅ Add better error handling with specific exceptions
5. ⏭️ Consider Phase 2 improvements (tests, monitoring, etc.)

---

## Need Help?

- Check `PHASE1_CHANGES.md` for detailed documentation
- Look at docstrings in each module
- Review examples in `app.py`
- Error messages now include helpful context

---

## What's Next?

Phase 2 will add:
- Comprehensive unit tests
- Retry logic with exponential backoff
- Health checks and monitoring
- Performance metrics
- Logging improvements

But you can use the system now with all Phase 1 improvements!
