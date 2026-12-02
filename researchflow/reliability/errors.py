"""Safe, source-neutral error codes shared by providers and the MCP boundary."""

from enum import StrEnum


class ErrorCode(StrEnum):
    """Stable categories independent of HTTPX and localized display text."""

    INVALID_REQUEST = "invalid_request"
    UNKNOWN_TOOL = "unknown_tool"
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    AUTHENTICATION = "authentication_error"
    PERMISSION_DENIED = "permission_denied"
    NETWORK_ERROR = "network_error"
    PARSE_ERROR = "parse_error"
    API_ERROR = "api_error"
    SERVER_ERROR = "server_error"
    HTTP_ERROR = "http_error"
    INTERNAL_ERROR = "internal_error"


_MESSAGES = {
    ErrorCode.INVALID_REQUEST: "Invalid academic request; check parameters",
    ErrorCode.UNKNOWN_TOOL: "Unknown academic tool",
    ErrorCode.NOT_FOUND: "Academic paper not found",
    ErrorCode.TIMEOUT: "Academic provider request timed out",
    ErrorCode.RATE_LIMITED: "Academic provider rate limit exceeded",
    ErrorCode.AUTHENTICATION: "Academic provider authentication failed",
    ErrorCode.PERMISSION_DENIED: "Academic provider denied access",
    ErrorCode.NETWORK_ERROR: "Unable to reach academic provider",
    ErrorCode.PARSE_ERROR: "Academic provider returned invalid metadata",
    ErrorCode.API_ERROR: "Academic provider returned an API error",
    ErrorCode.SERVER_ERROR: "Academic provider returned a server error",
    ErrorCode.HTTP_ERROR: "Academic provider returned an unexpected HTTP status",
    ErrorCode.INTERNAL_ERROR: "Academic provider failed unexpectedly",
}


class AcademicError(Exception):
    """Expected failure with fixed public text and trusted implementation metadata.

    Source is the provider identifier chosen by code, never upstream text.
    No request, response, URL, headers or arbitrary exception message is stored.
    This category alone does not decide retries or perform them.
    """

    def __init__(self, code: ErrorCode, *, source: str, http_status: int | None = None, retry_after_seconds: float | None = None) -> None:
        self.code = code
        self.source = source
        self.http_status = http_status
        # Internal numeric scheduling hint; excluded from the public contract.
        self.retry_after_seconds = retry_after_seconds
        super().__init__(_MESSAGES[code])

    def to_dict(self) -> dict[str, str | int]:
        """Return only the explicit, safe error contract for protocol rendering."""
        result: dict[str, str | int] = {"code": self.code.value, "message": str(self), "source": self.source}
        if self.http_status is not None:
            result["http_status"] = self.http_status
        return result


def error_for_http_status(status: int, *, source: str, retry_after_seconds: float | None = None) -> AcademicError:
    """Classify a failed status without copying response bodies or credentials."""
    if status in {400, 422}:
        code = ErrorCode.INVALID_REQUEST
    elif status == 401:
        code = ErrorCode.AUTHENTICATION
    elif status == 403:
        code = ErrorCode.PERMISSION_DENIED
    elif status == 429:
        code = ErrorCode.RATE_LIMITED
    elif status in {408, 504}:
        code = ErrorCode.TIMEOUT
    elif 500 <= status <= 599:
        code = ErrorCode.SERVER_ERROR
    else:
        # HTTP 404 at the API endpoint is not proof that a paper is absent.
        code = ErrorCode.HTTP_ERROR
    return AcademicError(code, source=source, http_status=status, retry_after_seconds=retry_after_seconds)
