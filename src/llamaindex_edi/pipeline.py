# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Helpers of the import pipeline that need no database: idempotency keys and safe error text."""

import hashlib
import json
import re
from collections.abc import Iterable, Sequence

from .client import Rule

# The most of a traceback that is stored on a document.
TRACEBACK_LIMIT = 8 * 1024

_URL_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_SECRET_PATTERN = re.compile(r"(?i)(bearer\s+|api[_-]?key[\"']?\s*[:=]\s*[\"']?)\S+")
_INLINE_PAYLOAD_PATTERN = re.compile(r"[{\[]\s*[\"']")
_JSON_MEMBER_PATTERN = re.compile(r"^\s*[\"'][^\"']*[\"']\s*:")


def classify_transaction_id(scope: str, rules: Sequence[Rule]) -> str:
    """LlamaCloud's idempotency key for classifying one document against these rules.

    scope names the document uniquely across every database that shares the LlamaCloud project, such as
    "<site>:<document name>". A second start with the same key returns the first job, so a job that was started but
    whose id was never stored is not paid for twice. The rules are part of the key: once a person edits a rule's
    description, a retry classifies again.
    """
    digest = hashlib.sha256(json.dumps([[rule.doctype, rule.description] for rule in rules]).encode()).hexdigest()[:16]
    return f"{scope}:{digest}"


def sanitize_traceback(text: str, secrets: Iterable[str] = ()) -> str:
    """Strip the given secrets, URLs, secrets written as bearer tokens or api_key pairs, and request payloads, then
    keep the last TRACEBACK_LIMIT characters of what remains.

    The tail is kept on purpose. The raising frame and the exception line are the last lines of a traceback, so they
    survive the cut. A payload that starts mid-line is cut at its start, so the exception class and message survive.
    Pretty-printed JSON member lines are replaced whole.
    """
    for secret in secrets:
        if secret:
            text = text.replace(secret, "<redacted>")
    text = _URL_PATTERN.sub("<url removed>", text)
    text = _SECRET_PATTERN.sub(r"\1<redacted>", text)
    text = "\n".join(strip_payload(line) for line in text.splitlines())
    if len(text) > TRACEBACK_LIMIT:
        marker = "[truncated]\n"
        text = marker + text[-(TRACEBACK_LIMIT - len(marker)) :]
    return text


def strip_payload(line: str) -> str:
    """line with a request payload removed: a JSON member line whole, an inline object or list from its start."""
    if _JSON_MEMBER_PATTERN.search(line):
        return "<payload removed>"
    match = _INLINE_PAYLOAD_PATTERN.search(line)
    if match:
        return line[: match.start()] + "<payload removed>"
    return line
