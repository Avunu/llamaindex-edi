# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.pipeline."""

import unittest

from llamaindex_edi.client import Rule
from llamaindex_edi.pipeline import TRACEBACK_LIMIT, classify_transaction_id, sanitize_traceback


class TestSanitizeTraceback(unittest.TestCase):
    def test_secrets_urls_and_payloads_are_removed(self):
        text = (
            "Traceback\n"
            "  call(api_key='abc123', url='https://api.example/v1?token=x')\n"
            '    "vendor": "Acme",\n'
            "ValueError: bad payload {'a': 1}\n"
        )

        cleaned = sanitize_traceback(text, ("s3cret",))

        self.assertNotIn("abc123", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("Acme", cleaned)
        self.assertIn("ValueError: bad payload <payload removed>", cleaned)

    def test_configured_secret_is_redacted_and_the_tail_kept(self):
        cleaned = sanitize_traceback("x" * 9000 + "\nKeyError: s3cret", ("s3cret",))

        self.assertTrue(cleaned.startswith("[truncated]"))
        self.assertTrue(cleaned.endswith("KeyError: <redacted>"))
        self.assertLessEqual(len(cleaned), TRACEBACK_LIMIT)

    def test_an_empty_secret_changes_nothing(self):
        self.assertEqual(sanitize_traceback("KeyError: x", ("",)), "KeyError: x")


class TestClassifyTransactionId(unittest.TestCase):
    RULES = (Rule(doctype="Purchase Order", description="A vendor's order confirmation"),)

    def test_the_key_is_stable_for_the_same_document_and_rules(self):
        first = classify_transaction_id("site:DOC-1", self.RULES)
        self.assertEqual(first, classify_transaction_id("site:DOC-1", list(self.RULES)))
        self.assertTrue(first.startswith("site:DOC-1:"))

    def test_another_document_or_an_edited_rule_changes_the_key(self):
        first = classify_transaction_id("site:DOC-1", self.RULES)
        self.assertNotEqual(first, classify_transaction_id("site:DOC-2", self.RULES))
        edited = [Rule(doctype="Purchase Order", description="An order confirmation")]
        self.assertNotEqual(first, classify_transaction_id("site:DOC-1", edited))
