"""
API Utilities module for Sales Prediction FastAPI service.
Provides standardized JSON response formatting and error handlers.
"""

from typing import Any, Dict
from fastapi.responses import JSONResponse

def success_response(data: Dict[str, Any], status_code: int = 200) -> JSONResponse:
    """Formats standardized success response."""
    return JSONResponse(
        status_code=status_code,
        content={"status": "success", "data": data}
    )

def error_response(message: str, status_code: int = 400, details: Any = None) -> JSONResponse:
    """Formats standardized error response."""
    content = {"status": "error", "message": message}
    if details:
        content["details"] = details
    return JSONResponse(status_code=status_code, content=content)
