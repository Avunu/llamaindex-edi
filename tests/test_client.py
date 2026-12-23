# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.client. _load_sdk is patched with fakes, so no network calls are made.

The fake client has the llama-cloud 2.x shape: client.files.create, client.classify.create and .get, and
client.extract.create and .get. The test api key is the literal "test-key".
"""

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from llamaindex_edi import client as llama_client
from llamaindex_edi.client import (
    Classification,
    ExtractionResult,
    LlamaPermanentError,
    LlamaTransientError,
    Rule,
)

API_KEY = "test-key"
FILE_PATH = "/tmp/invoice.pdf"
FILE_ID = "dfl-1"
JOB_ID = "job-1"
RULES = [Rule(doctype="ToDo", description="Follow-up requests")]
SCHEMA = {"type": "object", "properties": {"description": {"type": "string"}}}
DEFAULT_DATA = {"description": "Call the vendor"}

TRANSIENT_STATUSES = (408, 425, 429, 500, 502, 503, 504)
PERMANENT_STATUSES = (400, 401, 403, 404, 409, 413, 422)


class _FakeApiError(Exception):
    """Stands in for llama_cloud.APIError, the base of every SDK error."""


class _FakeStatusError(_FakeApiError):
    """Stands in for llama_cloud.APIStatusError, which carries status_code."""

    def __init__(self, status_code: int, body: object = None) -> None:
        super().__init__(f"Error code: {status_code} - {body}")
        self.status_code = status_code
        self.body = body


class _FakeConnectionError(_FakeApiError):
    """Stands in for llama_cloud.APIConnectionError, which APITimeoutError also subclasses."""


def _job(status: str = "COMPLETED", **fields: object) -> SimpleNamespace:
    return SimpleNamespace(id=JOB_ID, status=status, **fields)


def _classify_job(
    doctype: str | None = "ToDo", confidence: float = 0.93, reasoning: str = "follow-up", **kwargs
) -> SimpleNamespace:
    result = SimpleNamespace(type=doctype, confidence=confidence, reasoning=reasoning)
    return _job(result=result, **kwargs)


def _extract_job(data: object = DEFAULT_DATA, **kwargs) -> SimpleNamespace:
    return _job(extract_result=data, **kwargs)


def _sdk_importers(tree: ast.Module) -> set[str]:
    """Names of the top-level statements or functions that import a llama_cloud package."""
    importers: set[str] = set()
    for node in tree.body:
        scope = node.name if isinstance(node, ast.FunctionDef) else "<module>"
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                names = [alias.name for alias in sub.names]
            elif isinstance(sub, ast.ImportFrom):
                names = [sub.module or ""]
            else:
                continue
            if any(name.startswith("llama_cloud") for name in names):
                importers.add(scope)
    return importers


class _SdkTestCase(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(llama_client, "_load_sdk")
        self.load_sdk = patcher.start()
        self.addCleanup(patcher.stop)

        self.client = mock.Mock()
        self.client.files.create.return_value = SimpleNamespace(id=FILE_ID)
        self.client.classify.create.return_value = SimpleNamespace(id=JOB_ID)
        self.client.extract.create.return_value = SimpleNamespace(id=JOB_ID)
        self.client.classify.get.return_value = _classify_job()
        self.client.extract.get.return_value = _extract_job()
        self.load_sdk.return_value = llama_client._Sdk(
            client=self.client,
            status_error=_FakeStatusError,
            connection_error=_FakeConnectionError,
            api_error=_FakeApiError,
        )

        # A fake clock: each sleep advances it, so wait_* runs instantly and its timeout is exact.
        self.now = 0.0
        self.sleeps: list[float] = []

        def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now += seconds

        for name, fake in (("_sleep", sleep), ("_monotonic", lambda: self.now)):
            clock = mock.patch.object(llama_client, name, side_effect=fake)
            clock.start()
            self.addCleanup(clock.stop)


class UploadTests(_SdkTestCase):
    def test_uploads_the_path_with_purpose_and_external_id(self) -> None:
        got = llama_client.upload(API_KEY, FILE_PATH, external_file_id="site:FILE-1")

        self.assertEqual(got, FILE_ID)
        self.load_sdk.assert_called_once_with(API_KEY)
        self.client.files.create.assert_called_once_with(
            file=Path(FILE_PATH), purpose="extract", external_file_id=mock.ANY
        )
        self.assertRegex(self.client.files.create.call_args.kwargs["external_file_id"], r"^site:FILE-1:[0-9a-f]{32}$")

    def test_a_second_upload_of_the_same_record_has_another_external_id(self) -> None:
        # LlamaCloud refuses the external id of a file it still holds.
        for _ in range(2):
            llama_client.upload(API_KEY, FILE_PATH, external_file_id="site:FILE-1")

        first, second = (call.kwargs["external_file_id"] for call in self.client.files.create.call_args_list)
        self.assertNotEqual(first, second)

    def test_external_id_is_optional(self) -> None:
        llama_client.upload(API_KEY, FILE_PATH)

        self.assertNotIn("external_file_id", self.client.files.create.call_args.kwargs)

    def test_response_without_id_is_permanent(self) -> None:
        self.client.files.create.return_value = SimpleNamespace(id=None)

        with self.assertRaises(LlamaPermanentError):
            llama_client.upload(API_KEY, FILE_PATH)


class StartClassifyTests(_SdkTestCase):
    def test_starts_a_job_with_rules_and_transaction_id(self) -> None:
        got = llama_client.start_classify(API_KEY, RULES, FILE_ID, transaction_id="site:LOG-1:abc")

        self.assertEqual(got, JOB_ID)
        self.client.classify.create.assert_called_once_with(
            file_input=FILE_ID,
            configuration={"rules": [{"type": "ToDo", "description": "Follow-up requests"}]},
            transaction_id="site:LOG-1:abc",
        )

    def test_transaction_id_is_optional(self) -> None:
        llama_client.start_classify(API_KEY, RULES, FILE_ID)

        self.assertNotIn("transaction_id", self.client.classify.create.call_args.kwargs)

    def test_no_rules_is_permanent_without_touching_sdk(self) -> None:
        with self.assertRaises(LlamaPermanentError):
            llama_client.start_classify(API_KEY, [], FILE_ID)

        self.load_sdk.assert_not_called()


class StartExtractTests(_SdkTestCase):
    def test_starts_a_per_document_job_against_the_schema(self) -> None:
        got = llama_client.start_extract(API_KEY, SCHEMA, FILE_ID)

        self.assertEqual(got, JOB_ID)
        self.client.extract.create.assert_called_once_with(
            file_input=FILE_ID,
            configuration={"data_schema": SCHEMA, "extraction_target": "per_doc", "tier": "agentic"},
        )

    def test_tier_can_be_chosen(self) -> None:
        llama_client.start_extract(API_KEY, SCHEMA, FILE_ID, tier="cost_effective")

        self.assertEqual(self.client.extract.create.call_args.kwargs["configuration"]["tier"], "cost_effective")


class PollClassifyTests(_SdkTestCase):
    def test_completed_job_returns_doctype_and_scores(self) -> None:
        got = llama_client.poll_classify(API_KEY, JOB_ID)

        self.assertEqual(got, Classification(doctype="ToDo", confidence=0.93, reasoning="follow-up"))
        self.client.classify.get.assert_called_once_with(JOB_ID)

    def test_running_and_pending_jobs_return_none(self) -> None:
        for status in ("PENDING", "RUNNING"):
            with self.subTest(status=status):
                self.client.classify.get.return_value = _job(status=status, result=None)

                self.assertIsNone(llama_client.poll_classify(API_KEY, JOB_ID))

    def test_unknown_status_keeps_waiting(self) -> None:
        self.client.classify.get.return_value = _job(status="QUEUED_FOR_REVIEW", result=None)

        self.assertIsNone(llama_client.poll_classify(API_KEY, JOB_ID))

    def test_no_result_maps_to_no_doctype(self) -> None:
        self.client.classify.get.return_value = _job(result=None)

        got = llama_client.poll_classify(API_KEY, JOB_ID)

        self.assertEqual(got, Classification(doctype=None, confidence=0.0, reasoning=""))

    def test_no_matching_rule_maps_to_no_doctype(self) -> None:
        self.client.classify.get.return_value = _classify_job(None, 0.4, "unsure")

        got = llama_client.poll_classify(API_KEY, JOB_ID)

        self.assertEqual(got, Classification(doctype=None, confidence=0.4, reasoning="unsure"))

    def test_failed_and_cancelled_jobs_are_permanent(self) -> None:
        for status in ("FAILED", "CANCELLED"):
            with self.subTest(status=status):
                self.client.classify.get.return_value = _job(status=status, error_message="quoted text")

                with self.assertRaises(LlamaPermanentError) as cm:
                    llama_client.poll_classify(API_KEY, JOB_ID)

                self.assertNotIn("quoted text", str(cm.exception))

    def test_empty_job_id_is_permanent_without_touching_sdk(self) -> None:
        with self.assertRaises(LlamaPermanentError):
            llama_client.poll_classify(API_KEY, "")

        self.load_sdk.assert_not_called()


class PollExtractTests(_SdkTestCase):
    def test_stores_the_extracted_data(self) -> None:
        got = llama_client.poll_extract(API_KEY, JOB_ID)

        self.assertEqual(got, ExtractionResult(data=DEFAULT_DATA, raw_json=json.dumps(DEFAULT_DATA)))
        self.client.extract.get.assert_called_once_with(JOB_ID)

    def test_running_job_returns_none(self) -> None:
        self.client.extract.get.return_value = _extract_job(None, status="RUNNING")

        self.assertIsNone(llama_client.poll_extract(API_KEY, JOB_ID))

    def test_result_that_is_not_one_object_is_permanent(self) -> None:
        for data in (None, [DEFAULT_DATA], "text"):
            with self.subTest(data=data):
                self.client.extract.get.return_value = _extract_job(data)

                with self.assertRaises(LlamaPermanentError):
                    llama_client.poll_extract(API_KEY, JOB_ID)

    def test_failed_job_is_permanent(self) -> None:
        self.client.extract.get.return_value = _extract_job(None, status="FAILED")

        with self.assertRaises(LlamaPermanentError):
            llama_client.poll_extract(API_KEY, JOB_ID)


class WaitTests(_SdkTestCase):
    def test_polls_until_the_job_completes(self) -> None:
        self.client.extract.get.side_effect = [
            _extract_job(None, status="PENDING"),
            _extract_job(None, status="RUNNING"),
            _extract_job(),
        ]

        got = llama_client.wait_extract(API_KEY, JOB_ID, interval_s=3)

        self.assertEqual(got.data, DEFAULT_DATA)
        self.assertEqual(self.client.extract.get.call_count, 3)
        self.assertEqual(self.sleeps, [3, 3])

    def test_completed_job_returns_without_sleeping(self) -> None:
        got = llama_client.wait_classify(API_KEY, JOB_ID)

        self.assertEqual(got.doctype, "ToDo")
        self.assertEqual(self.sleeps, [])

    def test_job_still_running_at_the_timeout_is_transient(self) -> None:
        self.client.classify.get.return_value = _job(status="RUNNING", result=None)

        with self.assertRaises(LlamaTransientError):
            llama_client.wait_classify(API_KEY, JOB_ID, timeout_s=10, interval_s=2)

        self.assertEqual(sum(self.sleeps), 10)

    def test_default_timeouts(self) -> None:
        self.client.classify.get.return_value = _job(status="RUNNING", result=None)
        self.client.extract.get.return_value = _extract_job(None, status="RUNNING")

        for wait, expected in ((llama_client.wait_classify, 300), (llama_client.wait_extract, 900)):
            with self.subTest(wait=wait.__name__):
                self.sleeps.clear()
                with self.assertRaises(LlamaTransientError):
                    wait(API_KEY, JOB_ID)
                self.assertGreaterEqual(sum(self.sleeps), expected)
                self.assertLess(sum(self.sleeps), expected + llama_client.DEFAULT_POLL_INTERVAL_S)

    def test_failed_job_stops_waiting(self) -> None:
        self.client.extract.get.side_effect = [
            _extract_job(None, status="RUNNING"),
            _extract_job(None, status="FAILED"),
        ]

        with self.assertRaises(LlamaPermanentError):
            llama_client.wait_extract(API_KEY, JOB_ID)

        self.assertEqual(len(self.sleeps), 1)


class ErrorMappingTests(_SdkTestCase):
    """Every call that reaches the SDK maps its failures the same way."""

    def _calls(self):
        return {
            "upload": (self.client.files.create, lambda: llama_client.upload(API_KEY, FILE_PATH)),
            "start_classify": (
                self.client.classify.create,
                lambda: llama_client.start_classify(API_KEY, RULES, FILE_ID),
            ),
            "start_extract": (
                self.client.extract.create,
                lambda: llama_client.start_extract(API_KEY, SCHEMA, FILE_ID),
            ),
            "poll_classify": (self.client.classify.get, lambda: llama_client.poll_classify(API_KEY, JOB_ID)),
            "poll_extract": (self.client.extract.get, lambda: llama_client.poll_extract(API_KEY, JOB_ID)),
        }

    def _assert_maps(self, error: BaseException, expected: type[Exception]) -> None:
        for name, (sdk_call, call) in self._calls().items():
            with self.subTest(call=name, error=repr(error)):
                sdk_call.side_effect = error
                with self.assertRaises(expected) as cm:
                    call()
                self.assertIsNone(cm.exception.__cause__)
                sdk_call.side_effect = None

    def test_status_codes_map_to_transient_or_permanent(self) -> None:
        for status in TRANSIENT_STATUSES:
            self._assert_maps(_FakeStatusError(status), LlamaTransientError)
        for status in PERMANENT_STATUSES:
            self._assert_maps(_FakeStatusError(status), LlamaPermanentError)

    def test_network_errors_are_transient(self) -> None:
        for error in (_FakeConnectionError("reset"), TimeoutError("timed out"), ConnectionError("network")):
            self._assert_maps(error, LlamaTransientError)

    def test_other_sdk_errors_are_permanent(self) -> None:
        self._assert_maps(_FakeApiError("response did not match the schema"), LlamaPermanentError)

    def test_unmapped_exception_propagates_unchanged(self) -> None:
        for name, (sdk_call, call) in self._calls().items():
            with self.subTest(call=name):
                sdk_call.side_effect = RuntimeError("unrelated")
                with self.assertRaises(RuntimeError) as cm:
                    call()
                self.assertNotIsInstance(cm.exception, (LlamaTransientError, LlamaPermanentError))
                sdk_call.side_effect = None

    def test_empty_key_is_permanent_without_touching_sdk(self) -> None:
        calls = (
            lambda: llama_client.upload("", FILE_PATH),
            lambda: llama_client.start_classify("", RULES, FILE_ID),
            lambda: llama_client.start_extract("", SCHEMA, FILE_ID),
            lambda: llama_client.poll_classify("", JOB_ID),
            lambda: llama_client.poll_extract("", JOB_ID),
        )
        for call in calls:
            with self.assertRaises(LlamaPermanentError):
                call()

        self.load_sdk.assert_not_called()


class SecretHandlingTests(_SdkTestCase):
    def test_api_key_never_appears_in_raised_messages(self) -> None:
        # Several fake errors carry the key in their messages or bodies, the worst case the SDK could produce.
        leaky_errors = [
            _FakeStatusError(401, body="token test-key rejected"),
            _FakeStatusError(503, body="test-key"),
            _FakeConnectionError("GET https://example.invalid?key=test-key failed"),
            _FakeApiError("bad test-key"),
            TimeoutError("test-key timed out"),
        ]
        calls = {
            "upload": (self.client.files.create, lambda: llama_client.upload(API_KEY, FILE_PATH)),
            "poll_extract": (self.client.extract.get, lambda: llama_client.poll_extract(API_KEY, JOB_ID)),
        }
        for error in leaky_errors:
            for name, (sdk_call, call) in calls.items():
                with (
                    self.subTest(call=name, error=type(error).__name__),
                    self.assertRaises((LlamaTransientError, LlamaPermanentError)) as cm,
                ):
                    sdk_call.side_effect = error
                    call()
                sdk_call.side_effect = None
                self._assert_key_free(cm.exception)

    def test_empty_key_message_is_key_free(self) -> None:
        with self.assertRaises(LlamaPermanentError) as cm:
            llama_client.start_extract("", SCHEMA, FILE_ID)

        self._assert_key_free(cm.exception)

    def _assert_key_free(self, exc: BaseException) -> None:
        self.assertNotIn(API_KEY, str(exc))
        self.assertNotIn(API_KEY, repr(exc))
        self.assertFalse(any(API_KEY in str(arg) for arg in exc.args))


class SeamTests(unittest.TestCase):
    def test_sdk_is_imported_only_inside_load_sdk(self) -> None:
        source = Path(llama_client.__file__).read_text(encoding="utf-8")

        self.assertEqual(_sdk_importers(ast.parse(source)), {"_load_sdk"})

    def test_load_sdk_builds_a_client_with_the_key_and_a_small_retry_budget(self) -> None:
        fake = SimpleNamespace(
            LlamaCloud=mock.Mock(return_value=mock.sentinel.client),
            APIStatusError=_FakeStatusError,
            APIConnectionError=_FakeConnectionError,
            APIError=_FakeApiError,
        )
        with mock.patch.dict("sys.modules", {"llama_cloud": fake}):
            sdk = llama_client._load_sdk(API_KEY)

        fake.LlamaCloud.assert_called_once_with(api_key=API_KEY, max_retries=llama_client.SDK_MAX_RETRIES)
        self.assertIs(sdk.client, mock.sentinel.client)
        self.assertIs(sdk.status_error, _FakeStatusError)
