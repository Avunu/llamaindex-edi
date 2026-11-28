# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.values."""

import unittest

from llamaindex_edi.values import (
    ConfigError,
    is_blank,
    json_object,
    parse_default_values,
    parse_duplicate_key_fields,
    parse_fieldnames,
    parse_total,
    requested_only,
    schema_values,
)


class TestParseDuplicateKeyFields(unittest.TestCase):
    def test_none_and_blank_input_give_no_fields(self):
        for raw in (None, "", "   ", " , ,"):
            with self.subTest(raw=raw):
                self.assertEqual(parse_duplicate_key_fields(raw), ())

    def test_whitespace_and_blank_parts_are_dropped(self):
        self.assertEqual(parse_duplicate_key_fields(" supplier ,  bill_no ,, "), ("supplier", "bill_no"))

    def test_order_is_kept(self):
        self.assertEqual(parse_duplicate_key_fields("bill_no,supplier"), ("bill_no", "supplier"))


class TestParseDefaultValues(unittest.TestCase):
    def test_none_and_blank_input_give_no_defaults(self):
        for raw in (None, "", "   "):
            with self.subTest(raw=raw):
                self.assertEqual(parse_default_values(raw), {})

    def test_a_json_object_is_returned_as_a_dict(self):
        self.assertEqual(
            parse_default_values('{"priority": "High", "seen_by.user": "Administrator"}'),
            {"priority": "High", "seen_by.user": "Administrator"},
        )

    def test_invalid_json_raises_a_config_error(self):
        with self.assertRaises(ConfigError) as cm:
            parse_default_values("{priority: High")
        self.assertEqual(cm.exception.code, "default_values_not_json")

    def test_a_json_value_that_is_not_an_object_raises_a_config_error(self):
        for raw in ('["High"]', '"High"', "3", "null"):
            with self.subTest(raw=raw), self.assertRaises(ConfigError) as cm:
                parse_default_values(raw)
            self.assertEqual(cm.exception.code, "default_values_not_object")


class TestParseTotal(unittest.TestCase):
    def test_plain_and_thousands_separated_totals_are_read(self):
        self.assertEqual(parse_total("1,234.50"), 1234.5)
        self.assertEqual(parse_total("1,234,567"), 1234567.0)
        self.assertEqual(parse_total("-1,234"), -1234.0)
        self.assertEqual(parse_total(" 99.5 "), 99.5)
        self.assertEqual(parse_total(12), 12.0)

    def test_a_comma_that_is_not_a_thousands_separator_makes_the_total_unreadable(self):
        # Stripping the comma of "1.234,50" would read it as 1.2345, so it is unreadable instead.
        for raw in ("1.234,50", "12,34", "1234,5", "1,23"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_total(raw))


class TestParseFieldnames(unittest.TestCase):
    def test_strips_drops_blanks_and_keeps_order(self):
        self.assertEqual(parse_fieldnames(" tax_id, ,email ,,username "), ("tax_id", "email", "username"))

    def test_none_and_blank_give_no_fieldnames(self):
        self.assertEqual(parse_fieldnames(None), ())
        self.assertEqual(parse_fieldnames("  "), ())


class TestJsonObject(unittest.TestCase):
    def test_blank_gives_an_empty_object_and_a_mapping_is_copied(self):
        self.assertEqual(json_object(None, "Field Map"), {})
        self.assertEqual(json_object("", "Field Map"), {})
        source = {"a": 1}
        copied = json_object(source, "Field Map")
        self.assertEqual(copied, source)
        self.assertIsNot(copied, source)

    def test_text_is_parsed_and_must_be_an_object(self):
        self.assertEqual(json_object('{"a": 1}', "Field Map"), {"a": 1})
        with self.assertRaises(ConfigError) as cm:
            json_object("[1]", "Field Map")
        self.assertEqual((cm.exception.code, str(cm.exception)), ("not_object", "Field Map must be a JSON object"))
        with self.assertRaises(ConfigError) as cm:
            json_object("{", "Field Map")
        self.assertEqual(cm.exception.code, "not_json")


class TestIsBlank(unittest.TestCase):
    def test_empty_values_are_blank(self):
        for value in (None, "", "  ", []):
            with self.subTest(value=value):
                self.assertTrue(is_blank("Data", value))

    def test_html_without_text_is_blank_only_for_a_text_editor(self):
        self.assertTrue(is_blank("Text Editor", "<p><br></p>"))
        self.assertTrue(is_blank("Text Editor", "<p>&nbsp;</p>"))
        self.assertFalse(is_blank("Text Editor", "<p>Call back</p>"))
        self.assertFalse(is_blank("Data", "<p><br></p>"))

    def test_zero_and_false_are_values(self):
        self.assertFalse(is_blank("Int", 0))
        self.assertFalse(is_blank("Check", False))


# The properties a target requested: a header field and a Table with two columns.
REQUESTED = {
    "supplier": {"type": "string"},
    "items": {"type": "array", "items": {"type": "object", "properties": {"item_code": {}, "qty": {}}}},
}


class TestRequestedValues(unittest.TestCase):
    def test_only_requested_header_values_and_columns_are_kept(self):
        values = {
            "supplier": "Acme",
            "supplier_tax_id": "12-345",
            "items": [{"item_code": "PAD", "qty": 2, "vendor_part": "X1"}, "not a row"],
        }
        self.assertEqual(
            requested_only(values, REQUESTED),
            {"supplier": "Acme", "items": [{"item_code": "PAD", "qty": 2}, "not a row"]},
        )

    def test_schema_values_keep_the_top_level_keys_of_the_schema(self):
        schema = {"properties": {"supplier": {}}}
        self.assertEqual(schema_values({"supplier": "Acme", "extra": 1}, schema), {"supplier": "Acme"})
