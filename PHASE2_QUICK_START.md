# Phase 2 Quick Start Guide

## TL;DR

Phase 2 is complete! Your RAG system now has **logging, retry logic, health checks, and tests**. Everything still works exactly as before.

---

## What's New?

### 1. Enhanced Logging 📝
Logs now go to files with automatic rotation and better structure.

```python
from src.utils.logging_config import get_logger

logger = get_logger(__name__)
logger.info("Processing", doc_id="123", size_kb=45)
```

**Log files location:** `logs/rag_system.log` and `logs/errors.log`

---

### 2. Automatic Retries 🔄
LLM calls now retry automatically on failures (3 attempts with exponential backoff).

**In search.py:**
```python
@retry_with_backoff(max_retries=3, base_delay=2.0, max_delay=30.0)
def _invoke_llm_with_retry(self, prompt: str):
    return self.llm.invoke(prompt)
```

**You can use it too:**
```python
from src.utils.retry import retry_with_backoff

@retry_with_backoff(max_retries=3)
def my_unreliable_function():
    # Will retry 3 times on failure
    pass
```

---

### 3. Health Checks 🏥
Check if all components are ready before processing.

```python
from src.utils.health import HealthChecker

checker = HealthChecker(vector_store, embedding_manager, llm)
status = checker.check_health()

if status.healthy:
    print("✓ Ready to go!")
```

**In app.py**, health check runs automatically on startup.

---

### 4. Unit Tests 🧪
45+ tests to ensure everything works.

```bash
# Run tests
pytest

# See coverage
pytest --cov=src tests/
```

---

## Quick Examples

### Example 1: Use Enhanced Logging
```python
from src.utils.logging_config import setup_logging, get_logger

# Setup (once at app start)
setup_logging(log_level="INFO", log_dir="logs")

# Use anywhere
logger = get_logger(__name__)
logger.info("User action", user_id="123", action="login")
```

### Example 2: Add Retry to Your Functions
```python
from src.utils.retry import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay=1.0)
def fetch_data_from_api():
    # Will retry on failure
    return requests.get("https://api.example.com")
```

### Example 3: Health Check Before Operations
```python
from src.utils.health import quick_health_check

if quick_health_check(vector_store, embedding_manager):
    # System ready
    process_request()
else:
    # System not ready
    return "Service unavailable"
```

---

## Running the App

### Same as Before
```bash
python app.py
```

### New: Check Logs
```bash
# View logs
cat logs/rag_system.log

# View errors only
cat logs/errors.log

# Follow logs in real-time
tail -f logs/rag_system.log
```

### New: Run Tests
```bash
# Install test dependencies first
pip install -e ".[dev]"

# Run tests
pytest

# Run with verbose output
pytest -v
```

---

## What Changed in app.py?

**Before (Phase 1):**
```python
def setup_logging(log_level: str = "INFO"):
    logging.basicConfig(level=logging.INFO)

# Simple logging
logging.info("Starting")
```

**After (Phase 2):**
```python
from src.utils.logging_config import setup_logging, get_logger
from src.utils.health import HealthChecker

# Enhanced logging with file rotation
setup_logging(log_level="INFO", log_dir="logs")

logger = get_logger(__name__)
logger.info("Starting", config=config.to_dict())

# Health check before processing
health_status = health_checker.check_health()
if health_status.healthy:
    logger.info("✓ All systems healthy")
```

---

## Common Tasks

### Task 1: Change Log Level
```python
# In app.py, change config
config = AppConfig(log_level="DEBUG")  # More verbose

# Or
config = AppConfig(log_level="WARNING")  # Less verbose
```

### Task 2: Enable JSON Logs
```python
# In app.py
setup_logging(
    log_level="INFO",
    structured=True  # JSON format
)
```

### Task 3: Add Health Check Endpoint
```python
# For API/web service
@app.get("/health")
def health():
    from src.utils.health import HealthChecker
    checker = HealthChecker(vector_store, embedding_manager)
    return checker.check_health().to_dict()
```

### Task 4: Customize Retry Behavior
```python
from src.utils.retry import retry_with_backoff

@retry_with_backoff(
    max_retries=5,        # Try 5 times
    base_delay=0.5,       # Start with 0.5s
    max_delay=10.0,       # Cap at 10s
    exceptions=(APIError,)  # Only retry on APIError
)
def my_function():
    pass
```

---

## File Structure (New)

```
RAG-2/
├── src/
│   ├── utils/              # NEW
│   │   ├── __init__.py
│   │   ├── logging_config.py  # Enhanced logging
│   │   ├── retry.py           # Retry logic
│   │   └── health.py          # Health checks
│   └── ...
├── tests/                  # NEW
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_chunker.py
│   ├── test_exceptions.py
│   └── test_utils.py
├── logs/                   # NEW (created on first run)
│   ├── rag_system.log
│   └── errors.log
└── ...
```

---

## FAQ

**Q: Do I need to change my code?**
A: No! Everything is backward compatible. New features are optional.

**Q: Where are the logs?**
A: In `logs/rag_system.log` and `logs/errors.log` (created on first run)

**Q: How do I run tests?**
A: `pip install -e ".[dev]"` then `pytest`

**Q: What happens when log files get big?**
A: Auto-rotation at 10MB, keeps 5 backups

**Q: Does retry logic slow things down?**
A: No - only activates on failures. No overhead when successful.

**Q: How do I disable file logging?**
A: In app.py, set `log_to_file=False` in setup_logging()

**Q: Can I use this in production?**
A: Yes! That's what it's designed for.

---

## Benefits Summary

| Feature | Benefit |
|---------|---------|
| Enhanced Logging | Track what's happening, debug issues |
| Retry Logic | Handle transient failures automatically |
| Health Checks | Know system status, prevent errors |
| Unit Tests | Confidence in changes, catch bugs |
| File Rotation | Prevents disk overflow |
| Structured Logs | Easy integration with monitoring tools |

---

## Next Steps

1. **Run the app**: `python app.py`
2. **Check logs**: `ls logs/`
3. **Run tests**: `pytest`
4. **Try health check**: Add to your workflow

---

## Getting Help

- **Detailed docs**: See `PHASE2_IMPLEMENTATION.md`
- **Phase 1 docs**: See `PHASE1_CHANGES.md`
- **Quick reference**: This file!

---

## Summary

✅ **What you get:**
- Automatic log file rotation
- LLM calls retry on failure
- Health checks before operations
- 45+ tests for confidence

✅ **What you don't need to do:**
- Change existing code (it still works)
- Manually retry failed operations
- Guess why things fail (check logs)
- Wonder if system is ready (health check)

**Your RAG system is now production-ready!** 🎉
