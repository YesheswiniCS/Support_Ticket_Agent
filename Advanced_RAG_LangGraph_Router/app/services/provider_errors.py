"""Safe provider error helpers that never include credential values."""


class ProviderAuthenticationError(RuntimeError):
    """Authentication failed for a named external provider."""

    def __init__(self, provider: str):
        self.provider = provider
        super().__init__(f"{provider} authentication failed.")


class ProviderUnavailableError(RuntimeError):
    """A configured provider could not be reached or lacks its selected model."""

    def __init__(self, provider: str, detail: str):
        self.provider = provider
        self.detail = detail
        super().__init__(f"{provider} is unavailable. {detail}")


class WebSearchError(RuntimeError):
    """A web search failed without preserving provider request details."""


def is_authentication_error(error: Exception) -> bool:
    """Recognize common authentication errors without inspecting their messages."""
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    if status in {401, 403}:
        return True
    return type(error).__name__ in {
        "AuthenticationError",
        "InvalidAPIKeyError",
        "UnauthorizedError",
    }
