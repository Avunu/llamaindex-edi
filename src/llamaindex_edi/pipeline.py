# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""The import pipeline for one stored document, run through a PipelineBackend.

The stages: classify the file against the rules, extract the fields of the rule's target, resolve its links, create the
draft, then confirm it when the rule says so. Each paid step is committed as soon as it is done, so a retry never bills
LlamaCloud twice: a stored classification or extraction is reused, and a LlamaCloud job whose id is stored is waited for
rather than started again.

The create stage runs under two locks, taken in this order by every job: one per source file content hash, then one per
target doctype. Inside them, one savepoint holds the file's duplicate check, the resolver, the draft insert and the
source file's copy. A duplicate, a totals mismatch, a required value left blank, or a linked record that was written
and then failed is rolled back and sent to review, so a person can fix the data and retry. Any other failure is
recorded as Failed before the locks are released, so the next job for the same doctype sees it.

The backend is the framework's: its document store and statuses, transactions, locks, queue, settings and draft insert.
How a job waits for LlamaCloud is the backend's too. A Frappe worker blocks; an Odoo queue job is postponed and runs
again.

The module also holds the helpers that need no backend: the classify idempotency key and safe error text.
"""

import hashlib
import json
import re
import traceback
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack, suppress
from typing import Any, Protocol

from . import client, resolver, schema
from .client import Classification, ExtractionResult, LlamaPermanentError, LlamaTransientError, Rule
from .resolver import Resolution, ResolverBackend
from .values import requested_only, schema_values

# The statuses a document moves through. Each backend stores them in its own words.
QUEUED = "queued"
CLASSIFYING = "classifying"
EXTRACTING = "extracting"
RESOLVING = "resolving"
NEEDS_REVIEW = "needs_review"
COMPLETED = "completed"
FAILED = "failed"
IGNORED = "ignored"
IN_PROGRESS_STATUSES = (QUEUED, CLASSIFYING, EXTRACTING, RESOLVING)
# Documents in these states can hold the record that a new document for the same file must not duplicate.
FILE_DUPLICATE_STATUSES = (COMPLETED, NEEDS_REVIEW)

# How long a run waits for each LlamaCloud job. A job still running at its limit is a transient failure, and the
# retry waits for the same job again.
CLASSIFY_TIMEOUT_S = 300
EXTRACT_TIMEOUT_S = 900
# A transient failure is retried once, automatically.
MAX_AUTO_RETRIES = 1
CREATE_LOCK_PREFIX = "llama-create:"
FILE_LOCK_PREFIX = "llama-file:"

# The most of a traceback that is stored on a document.
TRACEBACK_LIMIT = 8 * 1024

# Keys that only LlamaCloud's ExtractRun envelope carries. Frappe logs written before run.data was stored hold it.
_ENVELOPE_KEY = "data_schema"

_URL_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_SECRET_PATTERN = re.compile(r"(?i)(bearer\s+|api[_-]?key[\"']?\s*[:=]\s*[\"']?)\S+")
_INLINE_PAYLOAD_PATTERN = re.compile(r"[{\[]\s*[\"']")
_JSON_MEMBER_PATTERN = re.compile(r"^\s*[\"'][^\"']*[\"']\s*:")


class LinkedWriteError(Exception):
    """A linked record was written and then failed, so the draft cannot be kept without it. Sent to review."""


class _FailureRecorded(Exception):
    """Raised after a create-stage failure was recorded and committed under the locks. process treats it as handled."""


class PipelineBackend(Protocol):
    """What the pipeline reads and writes through a framework.

    doc is the framework's stored document (Frappe's Llama Document Log, Odoo's llamaindex.document). The pipeline
    reads and sets these attributes on it directly, and the backend's commit stores them: retry_count, llama_file_id,
    classify_job_id, extract_job_id, classification_confidence, classification_reasoning, raw_extracted_json,
    content_hash, resolution_notes and error_traceback. Everything else about the document goes through the backend.

    settings is the backend's settings object, with enabled, min_classification_confidence, fuzzy_match_threshold,
    doctype_rules and entity_matches. Each rule row has target_doctype, classification_description, included_fields,
    reconciliation_field, duplicate_key_fields and default_values, and may have extract_tier and confirm_method.
    """

    # The rule row attribute that LlamaCloud classifies by: target_doctype (Frappe), code (Odoo, where one model can
    # take more than one kind of document).
    rule_key: str
    # Errors that send the draft to review rather than failing it: the app's duplicate and totals errors, and its
    # error for a required value left blank.
    review_errors: tuple[type[BaseException], ...]
    # Errors worth one automatic retry, besides LlamaTransientError: a timeout waiting for a lock.
    retry_errors: tuple[type[BaseException], ...]
    # Errors that are not failures and pass through process untouched, such as Odoo's postponement.
    postpone_errors: tuple[type[BaseException], ...]

    # Settings and messages.

    def settings(self) -> Any: ...

    def api_key(self, settings: Any) -> str: ...

    def message(self, code: str, doc: Any, **params: Any) -> str:
        """The stored text for a failure the pipeline names: disabled, no_api_key, no_rules, rule_missing (key) and
        stale.
        """
        ...

    def secrets(self) -> tuple[str, ...]:
        """The configured LlamaCloud key, so it is removed from stored text. Empty when unavailable."""
        ...

    def log(self, doc: Any, stage: str, **fields: object) -> None:
        """Write one structured line: the document and metadata only, never payloads."""
        ...

    # The document.

    def check(self, doc: Any, settings: Any) -> str | None:
        """Why the framework cannot run this document, such as a missing import user, or None."""
        ...

    def created(self, doc: Any) -> bool:
        """True once the document names the record it created."""
        ...

    def detected_key(self, doc: Any) -> str | None:
        """The rule key the stored classification names."""
        ...

    def set_detected(self, doc: Any, key: str | None, rule: Any) -> None:
        """Store the classification's rule key, and its rule row, which is None when no rule has that key."""
        ...

    def set_status(self, doc: Any, status: str, *, error: str | None = None) -> None:
        """Store one of the statuses above and, when given, the error text. The caller commits."""
        ...

    def set_created(self, doc: Any, target_doctype: str, record: Any) -> None: ...

    def commit(self, doc: Any) -> None:
        """Store what was set on doc, and commit the transaction."""
        ...

    def rollback(self, doc: Any) -> Any:
        """Discard the uncommitted work, and return doc as it is stored."""
        ...

    def enqueue_retry(self, doc: Any, attempt: int) -> None:
        """Queue the automatic retry, to run once the current transaction commits."""
        ...

    # The source file and LlamaCloud.

    def is_inline_image(self, doc: Any) -> bool:
        """True when the file is part of the email rather than a document sent with it: a small image, or one the
        body shows.
        """
        ...

    def scope(self, doc: Any) -> str:
        """The document's name across every database that shares the LlamaCloud project, such as "<site>:<name>"."""
        ...

    def upload(self, doc: Any, api_key: str) -> str:
        """Upload the source file to LlamaCloud and return its file id."""
        ...

    def source_hash(self, doc: Any) -> str | None:
        """The source file's content hash."""
        ...

    def wait(self, doc: Any, kind: str, api_key: str, job_id: str, timeout_s: int) -> Any:
        """The result of the LlamaCloud job, kind "classify" or "extract": client.Classification or
        client.ExtractionResult. LlamaTransientError when it still runs after timeout_s. Odoo postpones instead of
        blocking, with one of postpone_errors.
        """
        ...

    def forget_job(self, doc: Any, fieldname: str) -> None:
        """Clear fieldname, the id of a LlamaCloud job that failed, and commit, so the next run starts a new job."""
        ...

    # The create stage.

    def target_backend(self, doc: Any, settings: Any) -> ResolverBackend:
        """The backend the target's schema is read and its links resolved through, such as Odoo's import user."""
        ...

    def lock(self, key: str) -> AbstractContextManager[Any]:
        """Hold the named lock until the transaction ends. Raises one of retry_errors after waiting too long."""
        ...

    def savepoint(self, doc: Any) -> AbstractContextManager[Any]:
        """Roll back everything written inside it when it raises, and nothing else that matters."""
        ...

    def check_file_duplicate(self, doc: Any) -> None:
        """Raise one of review_errors when another document of the same content hash, in FILE_DUPLICATE_STATUSES,
        created a record that still exists and is not cancelled.
        """
        ...

    def sender_email(self, doc: Any) -> str | None: ...

    def draft_settings(self, rule: Any) -> Any:
        """The rule's settings for the draft insert, read before the locks are taken, so a rule that cannot be read
        fails the document without them: its duplicate key fields, default values and reconciliation field.
        """
        ...

    def insert_draft(
        self,
        doc: Any,
        target: ResolverBackend,
        rule: Any,
        draft_settings: Any,
        data: dict[str, Any],
        resolution: Resolution,
    ) -> Any:
        """Insert the draft from draft_settings and the resolved values, attach the source file, and return the
        record.
        """
        ...

    def confirm(self, record: Any, method: str) -> list[str]:
        """Run the rule's confirm method on the draft, in a savepoint of its own. A note when it failed."""
        ...

    def rolled_back_label(self, doctype: str, record_id: Any) -> str:
        """How a note names a record the resolver created and the rollback removed."""
        ...

    def error_text(self, exc: BaseException) -> str:
        """The review note for one of review_errors."""
        ...

    # The stale sweep.

    def stale_documents(self) -> Iterable[Any]:
        """Documents in IN_PROGRESS_STATUSES unchanged for longer than a live job could take."""
        ...

    def job_is_live(self, doc: Any) -> bool:
        """True while the document's queue job is still waiting or running."""
        ...

    def fail_if_stale(self, doc: Any, message: str) -> bool:
        """Set the document to Failed with message when it is still stale, and return whether it was."""
        ...


def process(backend: PipelineBackend, doc: Any, attempt: int | None = None) -> None:
    """Run the pipeline for one document and write a terminal status. Never raises, except backend.postpone_errors.

    attempt is the retry_count the job was queued for. A job whose attempt is no longer the document's retry_count
    does nothing, and None skips that check. A LlamaTransientError or one of backend.retry_errors is retried once
    automatically; any other error is recorded as Failed with a sanitized traceback.
    """
    try:
        _run(backend, doc, attempt)
    except backend.postpone_errors:
        raise
    except (LlamaTransientError, *backend.retry_errors) as exc:
        record_failure(backend, doc, exc, retry=True, attempt=attempt)
    except _FailureRecorded:
        backend.log(doc, "failed", outcome="recorded in the create stage")
    except Exception as exc:
        record_failure(backend, doc, exc, retry=False, attempt=attempt)


def fail_stale_documents(backend: PipelineBackend) -> int:
    """Set every stale document whose queue job is gone to Failed, and return how many.

    That makes it retryable, and it no longer blocks a new document for its file. It covers a worker killed mid-job and
    a queued document whose job was never created. A document whose job still waits or runs is left alone, because a
    long queue is not a failure.
    """
    failed = 0
    for doc in backend.stale_documents():
        if backend.job_is_live(doc):
            continue
        try:
            if backend.fail_if_stale(doc, backend.message("stale", doc)):
                failed += 1
                backend.log(doc, "failed", error="StaleLog")
        except Exception as exc:
            with suppress(Exception):
                backend.rollback(doc)
            backend.log(doc, "sweep", outcome="skipped", error=type(exc).__name__)
    return failed


def _run(backend: PipelineBackend, doc: Any, attempt: int | None) -> None:
    """The stages. Each checkpoint is committed before the next stage starts."""
    settings = backend.settings()
    if attempt is not None and (doc.retry_count or 0) != attempt:
        backend.log(doc, "guard", outcome="skipped", reason="superseded by a newer attempt")
        return
    if backend.created(doc):
        backend.log(doc, "guard", outcome="skipped", reason="record already created")
        return
    if not settings.enabled:
        _checkpoint(backend, doc, FAILED, error=backend.message("disabled", doc))
        return
    problem = backend.check(doc, settings)
    if problem:
        _checkpoint(backend, doc, FAILED, error=problem)
        return
    doc.error_traceback = ""
    if backend.is_inline_image(doc):
        _checkpoint(backend, doc, IGNORED)
        return
    api_key = backend.api_key(settings)
    if not api_key:
        _checkpoint(backend, doc, FAILED, error=backend.message("no_api_key", doc))
        return

    if not _classification_is_reusable(backend, doc, settings) and not _classify(backend, doc, settings, api_key):
        return

    key = backend.detected_key(doc)
    rule = _rule_for(backend, settings, key)
    if rule is None:
        _checkpoint(backend, doc, FAILED, error=backend.message("rule_missing", doc, key=key))
        return
    target = backend.target_backend(doc, settings)
    doctype = rule.target_doctype
    included_fields = schema.parse_included_fields(rule.included_fields)
    reconciliation_field = rule.reconciliation_field or None
    # The properties the target requested. The match keys are added to the schema after this, so they are not in it.
    requested = schema.target_properties(target, doctype, included_fields, reconciliation_field=reconciliation_field)
    data_schema = schema.build_json_schema_for_doctype(
        target,
        doctype,
        included_fields,
        reconciliation_field=reconciliation_field,
        match_keys=resolver.match_keys(target, doctype, settings, rule),
    )
    if doc.raw_extracted_json:
        data = stored_extraction(doc.raw_extracted_json)
    else:
        data = _extract(backend, doc, rule, data_schema, api_key)
    data = schema_values(data, data_schema)
    if not doc.content_hash:
        doc.content_hash = backend.source_hash(doc) or ""
    # The commit ends the transaction, so the locks are taken in the next one, and the duplicate checks under them see
    # every record committed before the locks were granted.
    _checkpoint(backend, doc, RESOLVING)
    _create_document(backend, doc, target, rule, data, settings, attempt, requested)


def _classify(backend: PipelineBackend, doc: Any, settings: Any, api_key: str) -> bool:
    """Classify the file and store the result. False when the run stops here."""
    rules = [
        Rule(doctype=getattr(row, backend.rule_key), description=row.classification_description)
        for row in settings.doctype_rules
    ]
    if not rules:
        _checkpoint(backend, doc, FAILED, error=backend.message("no_rules", doc))
        return False
    _checkpoint(backend, doc, CLASSIFYING)
    if not doc.classify_job_id:
        file_id = _uploaded_file_id(backend, doc, api_key)
        doc.classify_job_id = client.start_classify(
            api_key, rules, file_id, transaction_id=classify_transaction_id(backend.scope(doc), rules)
        )
        # Commit the job id before waiting, so a retry waits for this job instead of starting another.
        _checkpoint(backend, doc, CLASSIFYING)
    result: Classification = _wait(backend, doc, "classify", api_key, doc.classify_job_id, CLASSIFY_TIMEOUT_S)
    doc.classify_job_id = ""
    if result.doctype != backend.detected_key(doc):
        # The extraction was made for the previous rule's schema, so it cannot be reused.
        doc.raw_extracted_json = ""
        doc.extract_job_id = ""
    rule = _rule_for(backend, settings, result.doctype)
    backend.set_detected(doc, result.doctype, rule)
    doc.classification_confidence = result.confidence
    doc.classification_reasoning = result.reasoning
    if rule is None or result.confidence < settings.min_classification_confidence:
        _checkpoint(backend, doc, NEEDS_REVIEW)
        return False
    # Commit the paid classification now, so a failure later in this run does not bill it again on retry.
    _checkpoint(backend, doc, CLASSIFYING)
    return True


def _extract(backend: PipelineBackend, doc: Any, rule: Any, data_schema: dict[str, Any], api_key: str) -> Any:
    """Extract the rule's fields, store the result, and return its data."""
    _checkpoint(backend, doc, EXTRACTING)
    if not doc.extract_job_id:
        file_id = _uploaded_file_id(backend, doc, api_key)
        tier = getattr(rule, "extract_tier", None)
        doc.extract_job_id = client.start_extract(api_key, data_schema, file_id, **({"tier": tier} if tier else {}))
        # Commit the job id before waiting. Extract has no idempotency key, so this id is the only guard against
        # paying for a second extraction on retry.
        _checkpoint(backend, doc, EXTRACTING)
    result: ExtractionResult = _wait(backend, doc, "extract", api_key, doc.extract_job_id, EXTRACT_TIMEOUT_S)
    doc.raw_extracted_json = result.raw_json
    doc.extract_job_id = ""
    # Commit the paid extraction before any later step can fail, so a retry does not bill it again.
    _checkpoint(backend, doc, EXTRACTING)
    return result.data


def _wait(backend: PipelineBackend, doc: Any, kind: str, api_key: str, job_id: str, timeout_s: int) -> Any:
    """backend.wait. When the remote job failed, was cancelled or is gone, forget its id and re-raise.

    A transient error keeps the id, so the retry waits for the same job. A permanent one clears it, so a retry starts a
    new job instead of waiting on a dead one.
    """
    try:
        return backend.wait(doc, kind, api_key, job_id, timeout_s)
    except LlamaPermanentError:
        backend.forget_job(doc, f"{kind}_job_id")
        raise


def _create_document(
    backend: PipelineBackend,
    doc: Any,
    target: ResolverBackend,
    rule: Any,
    data: dict[str, Any],
    settings: Any,
    attempt: int | None,
    requested: dict[str, Any],
) -> None:
    """The create stage, under the file lock and the lock for the target doctype.

    The file lock comes first, so jobs for one file run one at a time whatever their doctype, and no job waits for a
    file lock while it holds a doctype lock. A failure is recorded as Failed while the locks are still held, then
    _FailureRecorded tells process that it is handled. The locks are not in the try, so a timeout waiting for one is
    retried.
    """
    draft_settings = backend.draft_settings(rule)
    with ExitStack() as held:
        if doc.content_hash:
            held.enter_context(backend.lock(FILE_LOCK_PREFIX + doc.content_hash))
        held.enter_context(backend.lock(CREATE_LOCK_PREFIX + rule.target_doctype))
        try:
            _create_in_savepoint(backend, doc, target, rule, draft_settings, data, settings, requested)
        except Exception as exc:
            record_failure(backend, doc, exc, retry=False, attempt=attempt)
            raise _FailureRecorded() from exc


def _create_in_savepoint(
    backend: PipelineBackend,
    doc: Any,
    target: ResolverBackend,
    rule: Any,
    draft_settings: Any,
    data: dict[str, Any],
    settings: Any,
    requested: dict[str, Any],
) -> None:
    """Check the file, resolve, insert the draft and attach the source file in one savepoint, then confirm.

    The resolver reads the full extracted data, match keys included. Only the values the target requested reach the
    draft, so a match key is read and never written. A clean draft, one the resolver did not flag, is confirmed when
    the rule names a confirm method; a confirm that fails leaves the draft for review.
    """
    doctype = rule.target_doctype
    resolution: Resolution | None = None
    try:
        with backend.savepoint(doc):
            backend.check_file_duplicate(doc)
            resolution = resolver.resolve_entities(
                target, doctype, data, settings, sender_email=backend.sender_email(doc)
            )
            if resolution.write_failed:
                raise LinkedWriteError("A linked record was written and then failed, so the draft was not kept.")
            resolution.values = requested_only(resolution.values, requested)
            resolution.child_rows = requested_only(resolution.child_rows, requested)
            record = backend.insert_draft(
                doc, target, rule, draft_settings, requested_only(data, requested), resolution
            )
    except (LinkedWriteError, *backend.review_errors) as exc:
        doc.resolution_notes = _review_notes(backend, resolution, exc)
        _checkpoint(backend, doc, NEEDS_REVIEW)
        return
    confirm_method = getattr(rule, "confirm_method", None)
    confirm_notes = backend.confirm(record, confirm_method) if confirm_method and not resolution.needs_review else []
    backend.set_created(doc, doctype, record)
    doc.resolution_notes = "\n".join(resolution.notes + confirm_notes)
    _checkpoint(backend, doc, NEEDS_REVIEW if resolution.needs_review or confirm_notes else COMPLETED)


def _review_notes(backend: PipelineBackend, resolution: Resolution | None, exc: BaseException) -> str:
    """Notes for an attempt that was rolled back.

    Records created inside the savepoint no longer exist after the rollback, so the note names them as rolled back.
    The resolver's own notes are kept, because they explain the review.
    """
    notes = list(resolution.notes) if resolution else []
    if resolution and resolution.created:
        created = ", ".join(backend.rolled_back_label(doctype, record_id) for doctype, record_id in resolution.created)
        notes.append(f"Rolled back, so these records were not kept: {created}.")
    notes.append(backend.error_text(exc))
    return "\n".join(notes)


def record_failure(
    backend: PipelineBackend, doc: Any, exc: BaseException, *, retry: bool, attempt: int | None = None
) -> None:
    """Roll back uncommitted work and record Failed with a sanitized traceback. Never raises.

    A retryable error gets one automatic retry while retry_count is below MAX_AUTO_RETRIES. The retry is queued in the
    same transaction, so it runs only once the Failed state and the new retry_count are stored. A job whose attempt is
    no longer current, and a document whose record exists, keep the state they have.
    """
    error_text = sanitize_traceback("".join(traceback.format_exception(exc)), backend.secrets())
    try:
        doc = backend.rollback(doc)
        if (attempt is not None and (doc.retry_count or 0) != attempt) or backend.created(doc):
            backend.log(doc, "failed", error=type(exc).__name__, outcome="stored state kept")
            return
        can_retry = retry and (doc.retry_count or 0) < MAX_AUTO_RETRIES
        if can_retry:
            doc.retry_count = (doc.retry_count or 0) + 1
        backend.set_status(doc, FAILED, error=error_text)
        if can_retry:
            backend.enqueue_retry(doc, doc.retry_count)
        backend.commit(doc)
        backend.log(doc, "failed", error=type(exc).__name__, retried=can_retry)
    except Exception as save_exc:
        # The save failed, so nothing from it may stay open when the caller's locks are released.
        with suppress(Exception):
            # A dead connection has no open transaction left to discard.
            backend.rollback(doc)
        backend.log(doc, "failed", error=type(exc).__name__, record_error=type(save_exc).__name__)


def _checkpoint(backend: PipelineBackend, doc: Any, status: str, *, error: str | None = None) -> None:
    """Store the status (and error text, when given), then commit."""
    backend.set_status(doc, status, error=error)
    backend.commit(doc)
    backend.log(doc, "checkpoint", status=status)


def _uploaded_file_id(backend: PipelineBackend, doc: Any, api_key: str) -> str:
    """The LlamaCloud file id of the source file. Uploads it, and commits the id, the first time."""
    if not doc.llama_file_id:
        doc.llama_file_id = backend.upload(doc, api_key)
        backend.commit(doc)
    return doc.llama_file_id


def _classification_is_reusable(backend: PipelineBackend, doc: Any, settings: Any) -> bool:
    """A stored classification is reused only when it names a rule key and meets the minimum confidence.

    A low-confidence result stays stored for audit, but the next run classifies again.
    """
    if not backend.detected_key(doc) or doc.classification_confidence is None:
        return False
    return doc.classification_confidence >= settings.min_classification_confidence


def _rule_for(backend: PipelineBackend, settings: Any, key: str | None) -> Any | None:
    if not key:
        return None
    return next((row for row in settings.doctype_rules if getattr(row, backend.rule_key) == key), None)


def stored_extraction(raw: str) -> Any:
    """The extracted data stored as raw JSON.

    A Frappe log written before run.data was stored holds the whole ExtractRun envelope. It is unwrapped, so a retry of
    such a log extracts the same data as a fresh run does.
    """
    parsed = json.loads(raw)
    if isinstance(parsed, dict) and _ENVELOPE_KEY in parsed and isinstance(parsed.get("data"), dict):
        return parsed["data"]
    return parsed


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


__all__ = [
    "CLASSIFYING",
    "COMPLETED",
    "EXTRACTING",
    "FAILED",
    "IGNORED",
    "IN_PROGRESS_STATUSES",
    "NEEDS_REVIEW",
    "QUEUED",
    "RESOLVING",
    "LinkedWriteError",
    "PipelineBackend",
    "classify_transaction_id",
    "fail_stale_documents",
    "process",
    "record_failure",
    "sanitize_traceback",
    "stored_extraction",
    "strip_payload",
]
