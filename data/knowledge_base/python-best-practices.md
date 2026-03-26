# Python Best Practices for Production Applications

## Code Organization

### Project Structure

A well-organized Python project should follow a clear structure:

```
project/
├── app/              # Application source code
│   ├── __init__.py
│   ├── main.py       # Entry point
│   ├── core/         # Core configuration and utilities
│   ├── api/          # API layer (routes, models)
│   ├── services/     # Business logic
│   └── models/       # Data models
├── tests/            # Test suite
├── docs/             # Documentation
├── scripts/          # Utility scripts
├── requirements.txt  # Dependencies
└── README.md
```

### Module Design Principles

1. **Single Responsibility**: Each module should do one thing well
2. **Explicit Dependencies**: Import what you need, don't rely on implicit state
3. **Dependency Injection**: Pass dependencies in, don't hardcode them
4. **Configuration Separation**: Keep config out of code, use environment variables

## Type Hints

Python 3.10+ supports modern type hints that improve code readability and enable static analysis:

```python
def process_items(items: list[str], max_count: int = 10) -> dict[str, int]:
    return {item: len(item) for item in items[:max_count]}
```

Use type hints for:
- Function parameters and return types
- Class attributes
- Complex data structures

## Error Handling

### Custom Exception Hierarchy

Define a clear exception hierarchy for your application:

```python
class AppError(Exception):
    """Base application error."""
    pass

class ValidationError(AppError):
    """Input validation failed."""
    pass

class NotFoundError(AppError):
    """Resource not found."""
    pass
```

### Best Practices

- Catch specific exceptions, not bare `except`
- Log errors with context (what was being attempted)
- Return user-friendly error messages via API
- Use structured error responses with error codes

## Configuration Management

Use Pydantic BaseSettings for type-safe configuration:

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str
    api_key: str
    debug: bool = False

    model_config = {"env_file": ".env"}
```

Benefits:
- Automatic environment variable reading
- Type validation at startup
- Default values
- Documentation through field descriptions

## Logging

Use structured logging for production applications:

```python
import logging

logger = logging.getLogger(__name__)

logger.info("Processing request", extra={
    "user_id": user_id,
    "action": "query",
    "duration_ms": duration
})
```

Guidelines:
- Use appropriate log levels (DEBUG, INFO, WARNING, ERROR)
- Include contextual information
- Use structured formats (JSON) for production
- Keep log messages concise but informative

## Testing

### Test Organization

```
tests/
├── conftest.py       # Shared fixtures
├── test_services.py  # Service layer tests
├── test_api.py       # API endpoint tests
└── test_models.py    # Model validation tests
```

### Testing Best Practices

1. **Use pytest** as the test framework
2. **Mock external dependencies** (APIs, databases)
3. **Test edge cases** and error paths
4. **Use fixtures** for setup/teardown
5. **Aim for meaningful coverage**, not 100%

## Dependency Management

- Pin exact versions for production: `requests==2.31.0`
- Use `requirements.txt` or `pyproject.toml`
- Separate dev dependencies from production dependencies
- Regularly update dependencies for security patches

## API Design

### RESTful Conventions

- Use nouns for resource endpoints (`/api/documents`, `/api/queries`)
- Use HTTP methods correctly (GET for read, POST for create)
- Return appropriate status codes (200, 201, 400, 404, 500)
- Use Pydantic models for request/response validation

### Error Responses

Always return structured error responses:

```json
{
    "error": "Document not found",
    "detail": "No document with ID 'abc123' exists",
    "status_code": 404
}
```

## Performance Considerations

1. **Use async/await** for I/O-bound operations
2. **Connection pooling** for database and HTTP connections
3. **Caching** for expensive computations
4. **Lazy initialization** for heavy resources
5. **Pagination** for large result sets
