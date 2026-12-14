"""Classification of LLM provider failures.

Provider SDKs (OpenAI/Groq, Anthropic, Gemini) raise different
exception types. This module maps them, by status code and
message text, to a small set of kinds and extracts the wait the
provider asks for, so the caller can decide: wait and retry,
shrink the request, or stop with a clear message.
"""

import re
from dataclasses import dataclass

import config


# kind -> (retryable, user-facing message)
KINDS = {
    "rate_limit": (
        True,
        "The model provider is rate-limiting requests "
        "(per-minute limit)."
    ),
    "rate_limit_long": (
        False,
        "The model provider's rate limit will not clear soon."
    ),
    "quota": (
        False,
        "The API quota for this key is exhausted (daily or "
        "plan limit)."
    ),
    "unavailable": (
        True,
        "The model provider is temporarily unavailable or "
        "overloaded."
    ),
    "timeout": (
        True,
        "The model provider did not respond in time."
    ),
    "network": (
        True,
        "The model provider could not be reached (network "
        "problem)."
    ),
    "too_large": (
        True,
        "The request was too large for the model's limits."
    ),
    "auth": (
        False,
        "The API key was rejected. Check the key in .env."
    ),
    "model_not_found": (
        False,
        "The configured model is not available for this key. "
        "Check the model name in .env."
    ),
    "other": (
        False,
        "The model provider returned an unexpected error."
    ),
}


_SECRET = re.compile(
    r"(gsk_[A-Za-z0-9]+|AIza[0-9A-Za-z_\-]+|sk-[A-Za-z0-9_\-]+)"
)

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")

_RETRY_TEXT = re.compile(
    r"(?:try again|retry)\s+in\s+"
    r"((?:\d+(?:\.\d+)?(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)

_RETRY_DELAY = re.compile(
    r"retrydelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


@dataclass
class ErrorInfo:
    kind: str
    retryable: bool
    retry_after: float | None
    status: int | None
    detail: str

    @property
    def message(self):
        return KINDS[self.kind][1]


class LLMServiceError(Exception):
    """The model could not produce an answer.

    Carries the retrieved sources so the UI can still show the
    manual excerpts that were found.
    """

    def __init__(self, info, sources=None, attempts=1):

        self.kind = info.kind
        self.retry_after = info.retry_after
        self.detail = info.detail
        self.sources = sources or []
        self.attempts = attempts

        super().__init__(self.user_message)

    @property
    def user_message(self):

        message = KINDS[self.kind][1]

        if self.retry_after and self.kind in (
            "rate_limit", "rate_limit_long", "quota"
        ):
            message += (
                f" The provider suggests waiting about "
                f"{format_wait(self.retry_after)}."
            )

        return message


def redact(text):

    return _SECRET.sub("[redacted]", text or "")


def format_wait(seconds):

    seconds = int(round(seconds))

    if seconds >= 3600:
        return f"{seconds // 3600}h {(seconds % 3600) // 60}m"

    if seconds >= 60:
        return f"{seconds // 60}m {seconds % 60}s"

    return f"{seconds}s"


def parse_retry_after(error, text):
    """Seconds the provider asks us to wait, if stated."""

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)

    if headers:

        try:
            value = headers.get("retry-after")
            if value:
                return float(value)
        except (ValueError, TypeError, AttributeError):
            pass

    match = _RETRY_TEXT.search(text)

    if match:

        seconds = 0.0

        for amount, unit in _DURATION.findall(match.group(1)):
            seconds += float(amount) * {
                "ms": 0.001, "s": 1, "m": 60, "h": 3600
            }[unit]

        return seconds

    match = _RETRY_DELAY.search(text)

    if match:
        return float(match.group(1))

    return None


def _status_of(error):

    for source in (error, getattr(error, "__cause__", None)):

        if source is None:
            continue

        for attr in ("status_code", "http_status", "code"):
            value = getattr(source, attr, None)
            if isinstance(value, int):
                return value

        response = getattr(source, "response", None)
        value = getattr(response, "status_code", None)

        if isinstance(value, int):
            return value

    return None


def classify_error(error, max_wait=None):
    """Map an exception to an ErrorInfo."""

    max_wait = (
        config.LLM_MAX_WAIT_SECONDS if max_wait is None
        else max_wait
    )

    text = f"{type(error).__name__}: {error}"
    low = text.lower()
    status = _status_of(error)
    retry_after = parse_retry_after(error, text)
    name = type(error).__name__.lower()

    def info(kind):
        return ErrorInfo(
            kind=kind,
            retryable=KINDS[kind][0],
            retry_after=retry_after,
            status=status,
            detail=redact(str(error))[:400],
        )

    if (
        status == 413
        or "request too large" in low
        or "too large for model" in low
        or "context length" in low
        or "maximum context" in low
        or "reduce your message size" in low
    ):
        return info("too_large")

    if (
        status in (401, 403)
        or "api key not valid" in low
        or "invalid api key" in low
        or "incorrect api key" in low
        or "api_key_invalid" in low
        or "authentication" in low
    ):
        return info("auth")

    if status == 404 or (
        "model" in low and "does not exist" in low
    ):
        return info("model_not_found")

    if (
        status == 429
        or "rate limit" in low
        or "resource_exhausted" in low
        or "resource exhausted" in low
        or "ratelimit" in name
        or "quota" in low
    ):

        if retry_after is not None:
            return info(
                "rate_limit" if retry_after <= max_wait
                else "rate_limit_long"
            )

        if re.search(
            r"per day|\btpd\b|\brpd\b|daily|billing|"
            r"exceeded your current quota|quota exceeded|"
            r"insufficient_quota",
            low,
        ):
            return info("quota")

        return info("rate_limit")

    if (
        "timeout" in name
        or "timed out" in low
        or isinstance(error, TimeoutError)
    ):
        return info("timeout")

    if "connection" in name or "connect error" in low:
        return info("network")

    if (
        status in (500, 502, 503, 504, 529)
        or "unavailable" in low
        or "overloaded" in low
        or "high demand" in low
        or "internal server error" in low
        or "bad gateway" in low
    ):
        return info("unavailable")

    return info("other")
