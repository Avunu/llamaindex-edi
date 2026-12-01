# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.pipeline.process and fail_stale_documents, over an in-memory backend.

The backend keeps a committed copy of the document and of the target's records, so a rollback is real. LlamaCloud is
replaced by mocks. The apps' own tests run the same stages against Frappe and Odoo.
"""

import copy
import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from test_resolver import MemoryBackend

from llamaindex_edi import client, pipeline
from llamaindex_edi.client import Classification, ExtractionResult, LlamaPermanentError, LlamaTransientError
from llamaindex_edi.pipeline import fail_stale_documents, process

DOC_FIELDS = {
    "retry_count": 0,
    "llama_file_id": "",
    "classify_job_id": "",
    "extract_job_id": "",
    "classification_confidence": None,
    "classification_reasoning": "",
    "raw_extracted_json": "",
    "content_hash": "",
    "resolution_notes": "",
    "error_traceback": "",
    "status": "queued",
    "detected": None,
    "created": None,
}
EXTRACTED = {"supplier": "Acme Supplies", "bill_no": "B-1", "extra": "not requested"}


def _extraction(data):
    return ExtractionResult(data=data, raw_json=json.dumps(data))


class Duplicate(Exception):
    pass


class LockTimeout(Exception):
    pass


class Postpone(Exception):
    pass


class MemoryPipeline:
    """A document store, queue and locks in memory. Tests read stored, the committed state."""

    rule_key = "target_doctype"
    review_errors = (Duplicate,)
    retry_errors = (LockTimeout,)
    postpone_errors = (Postpone,)

    def __init__(self, target):
        self.target = target
        self.settings_ = SimpleNamespace(
            enabled=True,
            api_key="key-1",
            min_classification_confidence=0.8,
            fuzzy_match_threshold=85,
            entity_matches=[SimpleNamespace(link_doctype="Supplier", auto_create=1, default_values='{"group": "A"}')],
            doctype_rules=[
                SimpleNamespace(
                    target_doctype="Invoice",
                    classification_description="A bill",
                    included_fields="supplier, bill_no",
                    reconciliation_field="",
                    duplicate_key_fields="",
                    default_values="",
                )
            ],
        )
        self.stored = {}
        self.records = copy.deepcopy(target.records)
        self.drafts = []
        self.retries = []
        self.locks = []
        self.log_lines = []
        self.problem = None
        self.inline = False
        self.duplicate = False
        self.insert_error = None
        self.confirmed = []
        self.confirm_note = []
        self.live_jobs = set()

    def document(self, **values):
        doc = SimpleNamespace(**{**DOC_FIELDS, **values})
        self.stored[id(doc)] = dict(vars(doc))
        return doc

    def saved(self, doc):
        return SimpleNamespace(**self.stored[id(doc)])

    def settings(self):
        return self.settings_

    def api_key(self, settings):
        return settings.api_key

    def message(self, code, doc, **params):
        return f"{code}{params or ''}"

    def secrets(self):
        return (self.settings_.api_key,)

    def log(self, doc, stage, **fields):
        self.log_lines.append((stage, fields))

    def check(self, doc, settings):
        return self.problem

    def created(self, doc):
        return bool(doc.created)

    def detected_key(self, doc):
        return doc.detected

    def set_detected(self, doc, key, rule):
        doc.detected = key

    def set_status(self, doc, status, *, error=None):
        doc.status = status
        if error is not None:
            doc.error_traceback = error

    def set_created(self, doc, target_doctype, record):
        doc.created = (target_doctype, record)

    def commit(self, doc):
        self.stored[id(doc)] = dict(vars(doc))
        self.records = copy.deepcopy(self.target.records)

    def rollback(self, doc):
        vars(doc).update(self.stored[id(doc)])
        self.target.records = copy.deepcopy(self.records)
        return doc

    def enqueue_retry(self, doc, attempt):
        self.retries.append(attempt)

    def is_inline_image(self, doc):
        return self.inline

    def scope(self, doc):
        return "site:LOG-1"

    def upload(self, doc, api_key):
        return client.upload(api_key, "/files/bill.pdf")

    def source_hash(self, doc):
        return "hash-1"

    def wait(self, doc, kind, api_key, job_id, timeout_s):
        return getattr(client, f"wait_{kind}")(api_key, job_id, timeout_s=timeout_s)

    def forget_job(self, doc, fieldname):
        self.rollback(doc)
        setattr(doc, fieldname, "")
        self.commit(doc)

    def target_backend(self, doc, settings):
        return self.target

    @contextmanager
    def lock(self, key):
        self.locks.append(key)
        yield

    @contextmanager
    def savepoint(self, doc):
        records = copy.deepcopy(self.target.records)
        try:
            yield
        except BaseException:
            self.target.records = records
            raise

    def check_file_duplicate(self, doc):
        if self.duplicate:
            raise Duplicate("This file was already processed.")

    def sender_email(self, doc):
        return "sales@acme.example"

    def draft_settings(self, rule):
        if rule.default_values == "bad":
            raise ValueError("default_values is not an object")
        return rule.default_values

    def insert_draft(self, doc, target, rule, draft_settings, data, resolution):
        if self.insert_error:
            raise self.insert_error
        self.drafts.append({**data, **resolution.values})
        return f"INV-{len(self.drafts)}"

    def confirm(self, record, method):
        self.confirmed.append((record, method))
        return list(self.confirm_note)

    def rolled_back_label(self, doctype, record_id):
        return f"{doctype} {record_id}"

    def error_text(self, exc):
        return str(exc)

    def stale_documents(self):
        return [doc for doc in self.stale if doc.status in pipeline.IN_PROGRESS_STATUSES]

    def job_is_live(self, doc):
        return id(doc) in self.live_jobs

    def fail_if_stale(self, doc, message):
        self.set_status(doc, "failed", error=message)
        self.commit(doc)
        return True


SUPPLIERS = [{"name": "SUP-1", "title": "Acme Supplies", "group": "A"}]


class PipelineCase(unittest.TestCase):
    def setUp(self):
        self.backend = MemoryPipeline(MemoryBackend({"Supplier": SUPPLIERS}))
        self.doc = self.backend.document()
        self.llama = {}
        for name, value in (
            ("upload", "file-1"),
            ("start_classify", "cls-1"),
            ("wait_classify", Classification(doctype="Invoice", confidence=0.95, reasoning="a bill")),
            ("start_extract", "ext-1"),
            ("wait_extract", ExtractionResult(data=EXTRACTED, raw_json=json.dumps(EXTRACTED))),
        ):
            patcher = mock.patch.object(client, name, return_value=value)
            self.llama[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def run_pipeline(self, attempt=0):
        process(self.backend, self.doc, attempt)
        return self.backend.saved(self.doc)


class TestStages(PipelineCase):
    def test_a_clean_document_is_created_and_completed(self):
        saved = self.run_pipeline()

        self.assertEqual(saved.status, "completed")
        self.assertEqual(saved.created, ("Invoice", "INV-1"))
        self.assertEqual(saved.detected, "Invoice")
        self.assertEqual((saved.classify_job_id, saved.extract_job_id), ("", ""))
        self.assertEqual(json.loads(saved.raw_extracted_json), EXTRACTED)
        self.assertEqual(saved.content_hash, "hash-1")
        # The draft gets the requested fields only, with the link resolved.
        self.assertEqual(self.backend.drafts, [{"supplier": "SUP-1", "bill_no": "B-1"}])
        self.assertEqual(self.backend.locks, ["llama-file:hash-1", "llama-create:Invoice"])
        self.llama["upload"].assert_called_once()
        classify_args = self.llama["start_classify"].call_args
        self.assertEqual(classify_args.args[1], [client.Rule("Invoice", "A bill")])
        self.assertTrue(classify_args.kwargs["transaction_id"].startswith("site:LOG-1:"))
        self.assertEqual(self.llama["start_extract"].call_args.kwargs, {})
        self.assertEqual(self.backend.confirmed, [])

    def test_stored_results_are_reused_and_not_billed_again(self):
        self.doc.detected = "Invoice"
        self.doc.classification_confidence = 0.9
        self.doc.raw_extracted_json = json.dumps({"data_schema": {}, "data": EXTRACTED})

        saved = self.run_pipeline()

        self.assertEqual(saved.status, "completed")
        for name in ("upload", "start_classify", "wait_classify", "start_extract", "wait_extract"):
            self.llama[name].assert_not_called()

    def test_a_stored_job_id_is_waited_for_not_started_again(self):
        # The same rule as before, so the stored extract job still fits.
        self.doc.detected = "Invoice"
        self.doc.classify_job_id = "cls-0"
        self.doc.extract_job_id = "ext-0"

        self.run_pipeline()

        self.llama["start_classify"].assert_not_called()
        self.llama["start_extract"].assert_not_called()
        self.assertEqual(self.llama["wait_classify"].call_args.args[1], "cls-0")
        self.assertEqual(self.llama["wait_extract"].call_args.args[1], "ext-0")

    def test_a_new_rule_discards_the_stored_extraction(self):
        self.doc.detected = "Invoice"
        self.doc.classification_confidence = 0.5
        self.doc.raw_extracted_json = json.dumps({"bill_no": "old"})
        self.llama["wait_classify"].return_value = Classification(doctype=None, confidence=0.0, reasoning="")

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.detected, saved.raw_extracted_json), ("needs_review", None, ""))

    def test_low_confidence_needs_review_and_extracts_nothing(self):
        self.llama["wait_classify"].return_value = Classification(doctype="Invoice", confidence=0.4, reasoning="?")

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.classification_confidence), ("needs_review", 0.4))
        self.llama["start_extract"].assert_not_called()

    def test_the_rule_tier_and_confirm_method_are_used_when_set(self):
        rule = self.backend.settings_.doctype_rules[0]
        rule.extract_tier = "agentic"
        rule.confirm_method = "submit"

        saved = self.run_pipeline()

        self.assertEqual(self.llama["start_extract"].call_args.kwargs, {"tier": "agentic"})
        self.assertEqual(self.backend.confirmed, [("INV-1", "submit")])
        self.assertEqual(saved.status, "completed")

    def test_a_failed_confirm_leaves_the_draft_for_review(self):
        self.backend.settings_.doctype_rules[0].confirm_method = "submit"
        self.backend.confirm_note = ["submit failed. The record was left as a draft."]

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.created), ("needs_review", ("Invoice", "INV-1")))
        self.assertIn("submit failed", saved.resolution_notes)

    def test_a_flagged_draft_is_not_confirmed(self):
        self.backend.settings_.doctype_rules[0].confirm_method = "submit"
        self.llama["wait_extract"].return_value = _extraction({"supplier": "Nobody", "bill_no": "B-1"})

        saved = self.run_pipeline()

        self.assertEqual(saved.status, "needs_review")
        self.assertEqual(self.backend.confirmed, [])


class TestGuards(PipelineCase):
    def test_a_superseded_attempt_does_nothing(self):
        self.doc.retry_count = 1

        saved = self.run_pipeline(attempt=0)

        self.assertEqual(saved.status, "queued")
        self.llama["upload"].assert_not_called()

    def test_a_document_with_a_record_is_left_alone(self):
        self.doc.created = ("Invoice", "INV-9")

        self.assertEqual(self.run_pipeline().status, "queued")

    def test_disabled_settings_and_framework_checks_fail_the_document(self):
        self.backend.settings_.enabled = False
        self.assertEqual(self.run_pipeline().error_traceback, "disabled")

        self.backend.settings_.enabled = True
        self.backend.problem = "No import user."
        self.assertEqual(self.run_pipeline().error_traceback, "No import user.")

    def test_an_inline_image_is_ignored(self):
        self.backend.inline = True

        self.assertEqual(self.run_pipeline().status, "ignored")

    def test_no_rules_fails_the_document(self):
        self.backend.settings_.doctype_rules = []

        self.assertEqual(self.run_pipeline().error_traceback, "no_rules")

    def test_a_classification_whose_rule_is_gone_fails_the_document(self):
        self.doc.detected = "Order"
        self.doc.classification_confidence = 0.9

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.error_traceback), ("failed", "rule_missing{'key': 'Order'}"))


class TestFailures(PipelineCase):
    def test_a_transient_error_is_retried_once(self):
        self.llama["wait_classify"].side_effect = LlamaTransientError("still running")

        saved = self.run_pipeline(attempt=0)
        self.assertEqual((saved.status, saved.retry_count, saved.classify_job_id), ("failed", 1, "cls-1"))
        self.assertIn("still running", saved.error_traceback)

        self.doc = self.backend.document(**vars(saved))
        saved = self.run_pipeline(attempt=1)
        self.assertEqual((saved.status, saved.retry_count), ("failed", 1))
        self.assertEqual(self.backend.retries, [1])
        # The retry waited for the same job.
        self.assertEqual(self.llama["start_classify"].call_count, 1)

    def test_a_failed_remote_job_is_forgotten_and_not_retried(self):
        self.llama["wait_extract"].side_effect = LlamaPermanentError("job failed")

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.extract_job_id, saved.retry_count), ("failed", "", 0))
        self.assertEqual(self.backend.retries, [])

    def test_a_postponement_passes_through(self):
        self.llama["wait_classify"].side_effect = Postpone()

        with self.assertRaises(Postpone):
            self.run_pipeline()
        self.assertEqual(self.backend.saved(self.doc).classify_job_id, "cls-1")

    def test_a_lock_timeout_is_retried(self):
        self.backend.lock = mock.Mock(side_effect=LockTimeout("busy"))

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.retry_count), ("failed", 1))

    def test_a_review_error_rolls_back_what_the_resolver_created(self):
        self.llama["wait_extract"].return_value = _extraction({"supplier": "Newco", "title": "Newco", "bill_no": "B-1"})
        self.backend.insert_error = Duplicate("Invoice B-1 exists.")

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.created), ("needs_review", None))
        self.assertIn("Rolled back, so these records were not kept: Supplier SUPPLIER-2.", saved.resolution_notes)
        self.assertTrue(saved.resolution_notes.endswith("Invoice B-1 exists."))
        self.assertEqual([row["name"] for row in self.backend.target.records["Supplier"]], ["SUP-1"])

    def test_unreadable_draft_settings_fail_before_the_locks(self):
        self.backend.settings_.doctype_rules[0].default_values = "bad"

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.retry_count), ("failed", 0))
        self.assertEqual(self.backend.locks, [])

    def test_a_file_duplicate_needs_review(self):
        self.backend.duplicate = True

        saved = self.run_pipeline()

        self.assertEqual(saved.status, "needs_review")
        self.assertEqual(self.backend.drafts, [])

    def test_a_linked_record_written_then_failed_needs_review(self):
        self.llama["wait_extract"].return_value = _extraction({"supplier": "Newco", "title": "Newco", "bill_no": "B-1"})
        self.backend.target.fail_create = "after"

        saved = self.run_pipeline()

        self.assertEqual(saved.status, "needs_review")
        self.assertIn("A linked record was written and then failed", saved.resolution_notes)
        self.assertEqual(self.backend.drafts, [])

    def test_any_other_create_error_fails_without_a_retry(self):
        self.backend.insert_error = RuntimeError("api_key=key-1 broke")

        saved = self.run_pipeline()

        self.assertEqual((saved.status, saved.retry_count, saved.created), ("failed", 0, None))
        self.assertIn("RuntimeError", saved.error_traceback)
        self.assertNotIn("key-1", saved.error_traceback)
        # The extraction was committed before the create stage, so a retry does not bill it again.
        self.assertTrue(saved.raw_extracted_json)
        self.assertIn(("failed", {"outcome": "recorded in the create stage"}), self.backend.log_lines)

    def test_a_failure_of_a_superseded_attempt_keeps_the_stored_state(self):
        def supersede(*args, **kwargs):
            self.doc.retry_count = 2
            self.backend.commit(self.doc)
            raise LlamaTransientError("late")

        self.llama["wait_classify"].side_effect = supersede

        saved = self.run_pipeline(attempt=0)

        self.assertEqual((saved.status, saved.retry_count), ("classifying", 2))
        self.assertEqual(self.backend.retries, [])


class TestStaleSweep(PipelineCase):
    def test_stale_documents_without_a_live_job_are_failed(self):
        stuck = self.backend.document(status="extracting")
        running = self.backend.document(status="classifying")
        done = self.backend.document(status="completed")
        self.backend.stale = [stuck, running, done]
        self.backend.live_jobs = {id(running)}

        self.assertEqual(fail_stale_documents(self.backend), 1)
        self.assertEqual(
            [self.backend.saved(doc).status for doc in (stuck, running, done)], ["failed", "classifying", "completed"]
        )
        self.assertEqual(self.backend.saved(stuck).error_traceback, "stale")


if __name__ == "__main__":
    unittest.main()
