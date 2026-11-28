# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.schema, over fake doctypes."""

import json
import unittest
from types import SimpleNamespace

from llamaindex_edi.schema import (
    MATCH_KEY_DESCRIPTION,
    RECONCILIATION_DESCRIPTION,
    SchemaError,
    build_json_schema_for_doctype,
    fieldtype_to_schema,
    parse_included_fields,
)


class TestParseIncludedFields(unittest.TestCase):
    def test_blank_values_return_none(self):
        for raw in (None, "", "   ", " , \n,"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_included_fields(raw))

    def test_splits_on_commas_and_newlines_and_strips_whitespace(self):
        self.assertEqual(
            parse_included_fields(" supplier, bill_no ,\nitems "),
            ["supplier", "bill_no", "items"],
        )

    def test_duplicates_are_removed_and_order_is_kept(self):
        self.assertEqual(parse_included_fields("items,supplier,items"), ["items", "supplier"])


class TestFieldtypeToSchema(unittest.TestCase):
    def test_text_and_link_map_to_string_with_label_description(self):
        for fieldtype in ("Data", "Small Text", "Text", "Link"):
            with self.subTest(fieldtype=fieldtype):
                self.assertEqual(
                    fieldtype_to_schema(fieldtype, "Supplier", "Supplier"),
                    {"type": "string", "description": "Supplier"},
                )

    def test_select_with_options_adds_options_to_description(self):
        self.assertEqual(
            fieldtype_to_schema("Select", "Mode", "Cash\nCard"),
            {"type": "string", "description": "Mode (Options: Cash\nCard)"},
        )

    def test_select_without_options_uses_label_only(self):
        for options in (None, ""):
            with self.subTest(options=options):
                self.assertEqual(
                    fieldtype_to_schema("Select", "Mode", options),
                    {"type": "string", "description": "Mode"},
                )

    def test_numeric_and_check_types(self):
        self.assertEqual(fieldtype_to_schema("Int", "Qty", None), {"type": "integer"})
        for fieldtype in ("Float", "Currency", "Percent"):
            with self.subTest(fieldtype=fieldtype):
                self.assertEqual(fieldtype_to_schema(fieldtype, "Amount", "currency"), {"type": "number"})
        self.assertEqual(fieldtype_to_schema("Check", "Paid", None), {"type": "boolean"})

    def test_date_uses_iso_format(self):
        self.assertEqual(
            fieldtype_to_schema("Date", "Posting Date", None),
            {"type": "string", "format": "date", "description": "YYYY-MM-DD"},
        )

    def test_unsupported_fieldtypes_return_none(self):
        unsupported = (
            "Section Break",
            "Column Break",
            "Tab Break",
            "HTML",
            "Button",
            "Fold",
            "Dynamic Link",
            "Attach",
            "Attach Image",
            "Password",
            "Table",
        )
        for fieldtype in unsupported:
            with self.subTest(fieldtype=fieldtype):
                self.assertIsNone(fieldtype_to_schema(fieldtype, "Label", "Options"))

    def test_long_text_text_editor_datetime_and_long_int_are_extracted(self):
        # The ToDo pipeline extracts its description, a Text Editor, and the resolver copies these value fieldtypes.
        self.assertEqual(fieldtype_to_schema("Long Text", "Notes", None), {"type": "string", "description": "Notes"})
        self.assertEqual(
            fieldtype_to_schema("Text Editor", "Description", None),
            {"type": "string", "description": "Description"},
        )
        self.assertEqual(
            fieldtype_to_schema("Datetime", "Due", None),
            {"type": "string", "format": "date-time", "description": "YYYY-MM-DD HH:MM:SS"},
        )
        self.assertEqual(fieldtype_to_schema("Long Int", "Pages", None), {"type": "integer"})


def _field(fieldname, fieldtype="Data", *, label=None, options=None, reqd=0, read_only=0):
    return SimpleNamespace(
        fieldname=fieldname,
        fieldtype=fieldtype,
        label=label or fieldname,
        options=options,
        reqd=reqd,
        read_only=read_only,
    )


def _meta(*fields, submittable=0):
    return SimpleNamespace(fields=list(fields), is_submittable=submittable)


# Fake DocTypes. Each one covers a rule of the default selection: required fields only, a required Table with its own
# required columns, a Table that is not required, the system fields that are always excluded, the workflow fields that
# are excluded for a submittable target only, and the fieldtypes that are never extracted.
FAKE_METAS = {
    "Fake Submittable": _meta(
        _field("supplier", "Link", reqd=1, options="Supplier"),
        _field("posting_date", "Date", reqd=1),
        _field("amount", "Currency", reqd=1),
        _field("bill_no"),
        _field("total", "Currency", read_only=1),
        _field("status", "Select", reqd=1, options="Draft\nSubmitted"),
        _field("docstatus", "Int", reqd=1),
        _field("amended_from", "Link", reqd=1, options="Fake Submittable"),
        _field("naming_series", "Select", reqd=1, options="FS-.####"),
        _field("attachment", "Attach", reqd=1),
        _field("secret", "Password", reqd=1),
        _field("linked", "Dynamic Link", reqd=1, options="linked_doctype"),
        _field("action", "Button", reqd=1),
        _field("layout", "Section Break", reqd=1),
        _field("lines", "Table", reqd=1, options="Fake Line"),
        _field("extras", "Table", options="Fake Line"),
        submittable=1,
    ),
    "Fake Plain": _meta(
        _field("supplier", "Link", reqd=1, options="Supplier"),
        _field("status", "Select", reqd=1, options="Open\nClosed"),
        _field("amended_from", "Link", reqd=1, options="Fake Plain"),
        _field("amount", "Currency"),
        _field("total", "Currency", read_only=1),
        _field("pages", "Long Int"),
    ),
    "Fake Line": _meta(
        _field("item_code", "Link", reqd=1, options="Item"),
        _field("item_name"),
        _field("qty", "Float", reqd=1),
        _field("rate", "Currency", reqd=1),
        _field("note"),
        _field("amount", "Currency", read_only=1),
        _field("sub_lines", "Table", reqd=1, options="Fake Sub Line"),
    ),
    "Fake Sub Line": _meta(
        _field("code", "Data", reqd=1),
        _field("detail"),
        _field("deeper", "Table", reqd=1, options="Fake Leaf"),
    ),
    "Fake Leaf": _meta(_field("x", "Data", reqd=1)),
}


class FakeBackend:
    """Frappe's excluded fields, over the fake doctypes."""

    excluded_fieldnames = frozenset({"naming_series", "amended_from"})
    workflow_fieldnames = frozenset({"status", "docstatus"})

    def get_meta(self, doctype):
        return FAKE_METAS[doctype]


BACKEND = FakeBackend()


class TestFakeMetaSchemas(unittest.TestCase):
    def test_default_selection_keeps_the_required_fields_of_a_submittable_target(self):
        schema = build_json_schema_for_doctype(BACKEND, "Fake Submittable")
        self.assertEqual(set(schema["properties"]), {"supplier", "posting_date", "amount", "lines"})
        json.dumps(schema)

    def test_default_selection_includes_a_required_table_with_its_required_columns(self):
        # No included_fields: the required Table lines is an array of objects, with its own required columns. The
        # required sub_lines Table is one level down, and its required deeper Table is past MAX_TABLE_DEPTH.
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable")["properties"]
        self.assertEqual(props["lines"]["type"], "array")
        row_props = props["lines"]["items"]["properties"]
        self.assertEqual(set(row_props), {"item_code", "qty", "rate", "sub_lines"})
        self.assertEqual(set(row_props["sub_lines"]["items"]["properties"]), {"code"})

    def test_default_selection_leaves_out_a_table_that_is_not_required(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable")["properties"]
        self.assertNotIn("extras", props)

    def test_long_int_reconciliation_field_is_an_integer_property(self):
        # The rule validator accepts Long Int as a reconciliation field, so the schema must extract it.
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", reconciliation_field="pages")["properties"]
        self.assertEqual(props["pages"], {"type": "integer", "description": RECONCILIATION_DESCRIPTION})

    def test_status_and_docstatus_are_excluded_only_for_submittable_targets(self):
        self.assertEqual(
            set(build_json_schema_for_doctype(BACKEND, "Fake Plain")["properties"]), {"supplier", "status"}
        )
        self.assertEqual(
            set(build_json_schema_for_doctype(BACKEND, "Fake Plain", ["status"])["properties"]), {"status"}
        )
        self.assertEqual(
            set(
                build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["supplier", "status", "docstatus"])[
                    "properties"
                ]
            ),
            {"supplier"},
        )

    def test_amended_from_and_naming_series_are_always_excluded(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", ["supplier", "amended_from"])["properties"]
        self.assertEqual(set(props), {"supplier"})
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["supplier", "naming_series"])["properties"]
        self.assertEqual(set(props), {"supplier"})

    def test_listed_fields_restrict_header_and_listed_table_columns(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["supplier", "lines", "item_code", "qty"])[
            "properties"
        ]
        self.assertEqual(set(props), {"supplier", "lines"})
        self.assertEqual(set(props["lines"]["items"]["properties"]), {"item_code", "qty"})

    def test_listed_table_without_listed_columns_gets_its_required_columns(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["lines"])["properties"]
        self.assertEqual(set(props), {"lines"})
        self.assertEqual(set(props["lines"]["items"]["properties"]), {"item_code", "qty", "rate", "sub_lines"})

    def test_table_recursion_stops_at_depth_two(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["lines", "sub_lines", "deeper", "code"])[
            "properties"
        ]
        row_props = props["lines"]["items"]["properties"]
        self.assertEqual(set(row_props), {"sub_lines"})
        self.assertEqual(set(row_props["sub_lines"]["items"]["properties"]), {"code"})

    def test_listed_read_only_and_system_fields_are_dropped(self):
        props = build_json_schema_for_doctype(
            BACKEND, "Fake Submittable", ["supplier", "total", "status", "amended_from"]
        )["properties"]
        self.assertEqual(set(props), {"supplier"})

    def test_row_field_without_listed_table_is_rejected(self):
        with self.assertRaises(SchemaError):
            build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["supplier", "item_code"])

    def test_unknown_listed_field_is_rejected(self):
        with self.assertRaises(SchemaError):
            build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["supplier", "no_such_field"])

    def test_only_read_only_fields_leave_an_empty_schema(self):
        with self.assertRaises(SchemaError):
            build_json_schema_for_doctype(BACKEND, "Fake Plain", ["total"])

    def test_empty_list_means_the_default_set(self):
        self.assertEqual(
            build_json_schema_for_doctype(BACKEND, "Fake Submittable", []),
            build_json_schema_for_doctype(BACKEND, "Fake Submittable"),
        )

    def test_numeric_reconciliation_field_is_added_for_reconciliation_only(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", reconciliation_field="amount")["properties"]
        self.assertEqual(set(props), {"supplier", "status", "amount"})
        self.assertEqual(props["amount"], {"type": "number", "description": RECONCILIATION_DESCRIPTION})
        self.assertIn("reconciliation", RECONCILIATION_DESCRIPTION)

    def test_read_only_numeric_reconciliation_field_is_added(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", reconciliation_field="total")["properties"]
        self.assertEqual(props["total"]["description"], RECONCILIATION_DESCRIPTION)

    def test_reconciliation_field_is_added_next_to_listed_fields(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", ["supplier"], reconciliation_field="amount")[
            "properties"
        ]
        self.assertEqual(set(props), {"supplier", "amount"})
        self.assertEqual(props["amount"]["description"], RECONCILIATION_DESCRIPTION)

    def test_missing_or_non_numeric_reconciliation_field_is_ignored(self):
        default = build_json_schema_for_doctype(BACKEND, "Fake Plain")["properties"]
        for fieldname in ("supplier", "status", "no_such_field", "item_code"):
            with self.subTest(fieldname=fieldname):
                props = build_json_schema_for_doctype(BACKEND, "Fake Plain", reconciliation_field=fieldname)[
                    "properties"
                ]
                self.assertEqual(props, default)

    def test_no_reconciliation_field_adds_nothing(self):
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", reconciliation_field=None)["properties"]
        self.assertNotIn("amount", props)
        self.assertNotIn("total", props)

    def test_schema_with_a_reconciliation_field_is_json_serialisable(self):
        json.dumps(build_json_schema_for_doctype(BACKEND, "Fake Submittable", reconciliation_field="amount"))

    def test_header_match_key_is_added_at_the_header(self):
        spec = {"fieldtype": "Data", "label": "Login Name", "options": None}
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", match_keys={"": {"login_name": spec}})[
            "properties"
        ]
        self.assertEqual(
            props["login_name"],
            {"type": "string", "description": MATCH_KEY_DESCRIPTION.format(label="Login Name")},
        )
        self.assertEqual(set(props), {"supplier", "status", "login_name"})

    def test_child_match_key_is_added_to_the_row_schema_and_not_the_header(self):
        # lines is listed with no columns, so it gets its required columns, and the match key joins them in the row.
        spec = {"fieldtype": "Data", "label": "Part Name", "options": None}
        props = build_json_schema_for_doctype(
            BACKEND, "Fake Submittable", ["lines"], match_keys={"lines": {"part_name": spec}}
        )["properties"]
        self.assertEqual(set(props), {"lines"})
        self.assertEqual(
            set(props["lines"]["items"]["properties"]),
            {"item_code", "qty", "rate", "sub_lines", "part_name"},
        )

    def test_match_key_already_in_the_schema_is_not_duplicated(self):
        default = build_json_schema_for_doctype(BACKEND, "Fake Plain")["properties"]
        spec = {"fieldtype": "Data", "label": "Other Label", "options": None}
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", match_keys={"": {"supplier": spec}})["properties"]
        self.assertEqual(props["supplier"], default["supplier"])
        self.assertEqual(set(props), set(default))

    def test_child_match_key_already_in_the_row_is_not_duplicated(self):
        default = build_json_schema_for_doctype(BACKEND, "Fake Submittable", ["lines"])["properties"]
        spec = {"fieldtype": "Currency", "label": "Rate", "options": None}
        props = build_json_schema_for_doctype(
            BACKEND, "Fake Submittable", ["lines"], match_keys={"lines": {"rate": spec}}
        )["properties"]
        self.assertEqual(props["lines"], default["lines"])

    def test_match_key_types_follow_the_fieldtype_and_fall_back_to_string(self):
        match_keys = {
            "": {
                "count_key": {"fieldtype": "Int", "label": "Count", "options": None},
                "date_key": {"fieldtype": "Date", "label": "Date", "options": None},
                "unknown_key": {"fieldtype": None, "label": "Unknown", "options": None},
            }
        }
        props = build_json_schema_for_doctype(BACKEND, "Fake Plain", match_keys=match_keys)["properties"]
        self.assertEqual(
            props["count_key"],
            {"type": "integer", "description": MATCH_KEY_DESCRIPTION.format(label="Count")},
        )
        self.assertEqual(props["date_key"]["type"], "string")
        self.assertEqual(props["date_key"]["format"], "date")
        self.assertEqual(
            props["unknown_key"],
            {"type": "string", "description": MATCH_KEY_DESCRIPTION.format(label="Unknown")},
        )

    def test_match_key_for_a_table_that_is_not_extracted_is_ignored(self):
        spec = {"fieldtype": "Data", "label": "Code", "options": None}
        props = build_json_schema_for_doctype(BACKEND, "Fake Submittable", match_keys={"extras": {"code_key": spec}})[
            "properties"
        ]
        self.assertNotIn("extras", props)
        self.assertNotIn("code_key", props)

    def test_match_key_below_the_first_table_level_is_ignored(self):
        # sub_lines is a Table inside lines. Keys are added only at the header and in the rows of a header Table.
        spec = {"fieldtype": "Data", "label": "Code", "options": None}
        props = build_json_schema_for_doctype(
            BACKEND, "Fake Submittable", match_keys={"sub_lines": {"code_key": spec}}
        )["properties"]
        self.assertNotIn("code_key", props)
        self.assertNotIn("code_key", props["lines"]["items"]["properties"])
        self.assertNotIn("sub_lines", props)

    def test_no_match_keys_leaves_the_schema_unchanged(self):
        default = build_json_schema_for_doctype(BACKEND, "Fake Plain")
        self.assertEqual(build_json_schema_for_doctype(BACKEND, "Fake Plain", match_keys={}), default)
        self.assertEqual(build_json_schema_for_doctype(BACKEND, "Fake Plain", match_keys=None), default)
