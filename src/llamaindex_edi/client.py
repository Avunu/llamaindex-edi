# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""The only module that talks to LlamaCloud.

_load_sdk is the only place that imports llama_cloud, and that import stays lazy. Public functions return the
app-owned dataclasses below, so SDK types never leave this module.

The llama-cloud 2.x API runs classify and extract as remote jobs. A file is uploaded once, a job is started on
it, and the job is then read by its id until it finishes. The functions follow that shape: upload, start_*,
poll_* (one read, None while the job is still running) and wait_* (poll until done). A caller that stores the
file id and job ids can resume a job after a crash or a timeout instead of starting, and paying for, another.
"""

import json
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

# Statuses that are worth one automatic retry. Other 4xx responses are permanent.
_RETRYABLE_STATUSES = frozenset({408, 425, 429})

# The SDK retries connection errors, 408, 409, 429 and 5xx itself, with backoff. The job has its own retry on
# top, so a short SDK budget keeps one failed call from running for minutes.
SDK_MAX_RETRIES = 2

# Upload purpose. It sets the storage and retention policy of the uploaded file on LlamaCloud.
UPLOAD_PURPOSE = "extract"
DEFAULT_EXTRACT_TIER = "agentic"
DEFAULT_CLASSIFY_TIMEOUT_S = 300
DEFAULT_EXTRACT_TIMEOUT_S = 900
DEFAULT_POLL_INTERVAL_S = 2.0

_RUNNING_STATES = frozenset({"PENDING", "RUNNING"})
_FAILED_STATES = frozenset({"FAILED", "CANCELLED"})
_COMPLETED = "COMPLETED"

T = TypeVar("T")

# Patched by tests, so wait_* runs without real sleeps.
_sleep = time.sleep
_monotonic = time.monotonic


@dataclass(frozen=True)
class Rule:
    doctype: str
    description: str


@dataclass(frozen=True)
class Classification:
    doctype: str | None
    confidence: float
    reasoning: str


@dataclass(frozen=True)
class ExtractionResult:
    data: dict[str, Any]
    raw_json: str


class LlamaTransientError(Exception):
    """Retryable: timeouts, network errors, HTTP 408, 425, 429 and 5xx, and a job still running at the wait limit."""


class LlamaPermanentError(Exception):
    """Not retryable: other 4xx, a job that FAILED or was CANCELLED, or a result of the wrong shape."""


@dataclass(frozen=True)
class _Sdk:
    """The SDK handles this module uses. Only _load_sdk builds one, and it never leaves this module."""

    client: Any
    status_error: type[Exception]
    connection_error: type[Exception]
    api_error: type[Exception]


def upload(api_key: str, file_path: str, *, external_file_id: str | None = None) -> str:
    """Upload one file and return its LlamaCloud file id (dfl-...).

    external_file_id is stored with the file on LlamaCloud, to trace it back to the record it came from. LlamaCloud
    answers 400 to an id that a file it still holds has, and it holds a file for days, so a unique suffix is added
    (":<hex>"). The same record can then be uploaded again, as a retry does.
    """
    _require_key(api_key)
    sdk = _load_sdk(api_key)
    kwargs: dict[str, Any] = {"file": Path(file_path), "purpose": UPLOAD_PURPOSE}
    if external_file_id:
        kwargs["external_file_id"] = f"{external_file_id}:{uuid.uuid4().hex}"
    with _translate_errors(sdk, "upload"):
        uploaded = sdk.client.files.create(**kwargs)
    return _job_id(uploaded, "upload")


def start_classify(api_key: str, rules: Sequence[Rule], file_id: str, *, transaction_id: str | None = None) -> str:
    """Start a classify job on an uploaded file and return the job id.

    transaction_id is LlamaCloud's idempotency key: a second start with the same key returns the first job,
    and the new request is ignored.
    """
    _require_key(api_key)
    if not rules:
        raise LlamaPermanentError("classify needs at least one rule")
    sdk = _load_sdk(api_key)
    kwargs: dict[str, Any] = {
        "file_input": file_id,
        "configuration": {"rules": [{"type": rule.doctype, "description": rule.description} for rule in rules]},
    }
    if transaction_id:
        kwargs["transaction_id"] = transaction_id
    with _translate_errors(sdk, "classify"):
        job = sdk.client.classify.create(**kwargs)
    return _job_id(job, "classify")


def start_extract(api_key: str, schema: dict[str, Any], file_id: str, *, tier: str = DEFAULT_EXTRACT_TIER) -> str:
    """Start an extract job against a JSON Schema and return the job id. One object per document."""
    _require_key(api_key)
    sdk = _load_sdk(api_key)
    configuration = {"data_schema": schema, "extraction_target": "per_doc", "tier": tier}
    with _translate_errors(sdk, "extract"):
        job = sdk.client.extract.create(file_input=file_id, configuration=configuration)
    return _job_id(job, "extract")


def poll_classify(api_key: str, job_id: str) -> Classification | None:
    """Read a classify job once. None while it is still running.

    A completed job with no result, or with no matching rule, maps to doctype None. The caller turns that into
    Needs Review.
    """
    job = _read_job(api_key, "classify", job_id)
    if job is None:
        return None
    result = job.result
    if result is None:
        return Classification(doctype=None, confidence=0.0, reasoning="")
    return Classification(
        doctype=result.type or None,
        confidence=float(result.confidence),
        reasoning=result.reasoning or "",
    )


def poll_extract(api_key: str, job_id: str) -> ExtractionResult | None:
    """Read an extract job once. None while it is still running."""
    job = _read_job(api_key, "extract", job_id)
    if job is None:
        return None
    data = job.extract_result
    if not isinstance(data, dict):
        raise LlamaPermanentError("extract job has no result object")
    return ExtractionResult(data=data, raw_json=json.dumps(data))


def wait_classify(
    api_key: str,
    job_id: str,
    *,
    timeout_s: float = DEFAULT_CLASSIFY_TIMEOUT_S,
    interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> Classification:
    """Poll a classify job until it finishes. LlamaTransientError when it is still running after timeout_s."""
    return _wait(lambda: poll_classify(api_key, job_id), "classify", timeout_s, interval_s)


def wait_extract(
    api_key: str,
    job_id: str,
    *,
    timeout_s: float = DEFAULT_EXTRACT_TIMEOUT_S,
    interval_s: float = DEFAULT_POLL_INTERVAL_S,
) -> ExtractionResult:
    """Poll an extract job until it finishes. LlamaTransientError when it is still running after timeout_s."""
    return _wait(lambda: poll_extract(api_key, job_id), "extract", timeout_s, interval_s)


# TypeVar, not PEP 695 type parameters: the Odoo port shares this file and runs on Python 3.11.
def _wait(poll: Callable[[], T | None], operation: str, timeout_s: float, interval_s: float) -> T:
    deadline = _monotonic() + timeout_s
    while True:
        result = poll()
        if result is not None:
            return result
        if _monotonic() >= deadline:
            # The job keeps running remotely. A caller that kept the job id can wait for it again.
            raise LlamaTransientError(f"{operation} job still running after {timeout_s:g} s")
        _sleep(interval_s)


def _read_job(api_key: str, operation: str, job_id: str) -> Any | None:
    """Get a classify or extract job. None while it runs; LlamaPermanentError when it failed or was cancelled."""
    _require_key(api_key)
    if not job_id:
        raise LlamaPermanentError(f"{operation} needs a job id")
    sdk = _load_sdk(api_key)
    resource = sdk.client.classify if operation == "classify" else sdk.client.extract
    with _translate_errors(sdk, operation):
        job = resource.get(job_id)
    status = str(getattr(job, "status", "") or "").upper()
    if status == _COMPLETED:
        return job
    if status in _FAILED_STATES:
        # The job's error_message is left out: it can quote the document.
        raise LlamaPermanentError(f"{operation} job ended {status}")
    # PENDING, RUNNING, or a state this version does not know yet: keep waiting, bounded by the wait timeout.
    return None


def _job_id(response: Any, operation: str) -> str:
    job_id = getattr(response, "id", None)
    if not job_id or not isinstance(job_id, str):
        raise LlamaPermanentError(f"{operation} returned no id")
    return job_id


def _require_key(api_key: str) -> None:
    # An empty key would make the SDK fall back to LLAMA_CLOUD_API_KEY from the environment.
    if not api_key:
        raise LlamaPermanentError("LlamaCloud API key is not configured")


@contextmanager
def _translate_errors(sdk: _Sdk, operation: str) -> Iterator[None]:
    """Map SDK and network failures to the app errors. Anything else passes through unchanged.

    The SDK exception is not chained (from None). Its message can carry the response body, and tasks.py
    stores the formatted exception chain in error_traceback.
    """
    try:
        yield
    except sdk.status_error as exc:
        raise _status_error(getattr(exc, "status_code", None), operation) from None
    except (TimeoutError, ConnectionError, sdk.connection_error) as exc:
        raise LlamaTransientError(f"{operation} hit a network error ({type(exc).__name__})") from None
    except sdk.api_error as exc:
        # Any other SDK error, for example a response that does not match the API schema.
        raise LlamaPermanentError(f"{operation} failed ({type(exc).__name__})") from None


def _status_error(status: int | None, operation: str) -> LlamaTransientError | LlamaPermanentError:
    # The message carries the status and operation only. The response body and the SDK message are left out.
    message = f"{operation} failed with HTTP status {status}"
    if status is not None and (status in _RETRYABLE_STATUSES or status >= 500):
        return LlamaTransientError(message)
    return LlamaPermanentError(message)


def _load_sdk(api_key: str) -> Any:
    """The only function that imports llama_cloud. Keep the import inside this body."""
    from llama_cloud import APIConnectionError, APIError, APIStatusError, LlamaCloud

    return _Sdk(
        client=LlamaCloud(api_key=api_key, max_retries=SDK_MAX_RETRIES),
        status_error=APIStatusError,
        connection_error=APIConnectionError,
        api_error=APIError,
    )
