# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.matching."""

import unittest
from types import SimpleNamespace

from rapidfuzz import fuzz

from llamaindex_edi.matching import (
    best_fuzzy_match,
    fuzzy_title_allowed,
    identifying_tokens,
    key_spec,
    sender_address,
)
from llamaindex_edi.meta import Field


class TestBestFuzzyMatch(unittest.TestCase):
    def test_returns_key_of_exact_match(self):
        choices = {"SUP-0001": "Acme Supplies", "SUP-0002": "Zenith Industries"}
        self.assertEqual(best_fuzzy_match("Acme Supplies", choices, 85), "SUP-0001")

    def test_match_ignores_case(self):
        self.assertEqual(best_fuzzy_match("ACME SUPPLIES", {"SUP-0001": "Acme Supplies"}, 85), "SUP-0001")

    def test_below_threshold_returns_none(self):
        self.assertIsNone(best_fuzzy_match("Acme", {"SUP-0002": "Zenith Industries"}, 85))

    def test_empty_choices_return_none(self):
        self.assertIsNone(best_fuzzy_match("Acme", {}, 85))

    def test_widget_10mm_does_not_match_widget_100mm(self):
        # The raw score clears the threshold, so only the digit-token rule rejects this match.
        self.assertGreaterEqual(fuzz.WRatio("Widget 10mm", "Widget 100mm"), 85)
        self.assertIsNone(best_fuzzy_match("Widget 10mm", {"ITEM-0100": "Widget 100mm"}, 85))

    def test_widget_10mm_matches_itself_not_widget_100mm(self):
        choices = {"ITEM-0010": "Widget 10mm", "ITEM-0100": "Widget 100mm"}
        self.assertEqual(best_fuzzy_match("Widget 10mm", choices, 85), "ITEM-0010")

    def test_warehouse_a_does_not_match_warehouse_b(self):
        # Both are above the threshold, so the single-letter token rule is what rejects this match.
        self.assertGreaterEqual(fuzz.WRatio("Warehouse A", "Warehouse B"), 85)
        self.assertIsNone(best_fuzzy_match("Warehouse A", {"WH-B": "Warehouse B"}, 85))

    def test_warehouse_a_matches_warehouse_a(self):
        choices = {"WH-A": "Warehouse A", "WH-B": "Warehouse B"}
        self.assertEqual(best_fuzzy_match("Warehouse A", choices, 85), "WH-A")


def _meta(title, *fields):
    by_name = {field.fieldname: field for field in fields}
    return SimpleNamespace(get_field=by_name.get, get_title_field=lambda: title)


class TestMatchingHelpers(unittest.TestCase):
    def test_identifying_tokens_are_numbers_and_single_letters(self):
        self.assertEqual(identifying_tokens("Widget 10mm, size B"), ["10mm", "b"])

    def test_a_prose_title_is_never_fuzzy_matched(self):
        self.assertFalse(fuzzy_title_allowed(_meta("description", Field("description", "Text Editor"))))
        self.assertTrue(fuzzy_title_allowed(_meta("supplier_name", Field("supplier_name", "Data"))))
        self.assertTrue(fuzzy_title_allowed(_meta("name")))

    def test_sender_address_drops_the_display_name(self):
        self.assertEqual(sender_address("Acme Sales <Sales@Acme.Example>"), "sales@acme.example")
        self.assertEqual(sender_address(" sales@acme.example "), "sales@acme.example")
        self.assertEqual(sender_address(None), "")
        self.assertEqual(sender_address("   "), "")

    def test_key_spec_describes_the_linked_field(self):
        meta = _meta("name", Field("tax_id", "Data", label="Tax ID"))
        self.assertEqual(key_spec(meta, "tax_id"), {"fieldtype": "Data", "label": "Tax ID", "options": None})
        self.assertEqual(key_spec(meta, "gone"), {"fieldtype": None, "label": "gone", "options": None})
