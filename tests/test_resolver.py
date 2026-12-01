# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.resolver, over an in-memory backend.

The apps' own tests run the same rules against Frappe and Odoo records. These cover the matching order, the notes,
auto-create and match_keys without a database.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from llamaindex_edi import matching
from llamaindex_edi.meta import Field
from llamaindex_edi.resolver import LinkRule, RecordWritten, link_rule, match_keys, resolve_entities
from llamaindex_edi.values import ConfigError


class FakeMeta:
    def __init__(self, name, fields, title="title", submittable=False):
        self.name = name
        self.fields = list(fields)
        self.is_submittable = submittable
        self._title = title

    def get_field(self, fieldname):
        return next((df for df in self.fields if df.fieldname == fieldname), None)

    def get_title_field(self):
        return self._title


METAS = {
    "Invoice": FakeMeta(
        "Invoice",
        [
            Field("supplier", "Link", label="Supplier", options="Supplier"),
            Field("bill_no", "Data", label="Bill No"),
            Field("total", "Currency", read_only=True),
            Field("items", "Table", options="Invoice Item"),
        ],
        title="bill_no",
    ),
    "Invoice Item": FakeMeta(
        "Invoice Item",
        [Field("item", "Link", label="Item", options="Item"), Field("qty", "Float")],
        title="item",
    ),
    "Supplier": FakeMeta(
        "Supplier",
        [
            Field("title", "Data", label="Supplier Name", reqd=True),
            Field("tax_id", "Data", label="Tax Id"),
            Field("group", "Data", label="Group", reqd=True),
        ],
    ),
    "Item": FakeMeta("Item", [Field("title", "Data", label="Item Name", reqd=True), Field("code", "Data")]),
    "Note": FakeMeta("Note", [Field("title", "Text Editor", label="Body")]),
}


class MemoryBackend:
    """Records held in dicts. An id is the record's name; a record with disabled set is never matched."""

    excluded_fieldnames = frozenset()
    workflow_fieldnames = frozenset()
    sender_match = "the sender's email"
    doctype_noun = "DocType"
    create_fills_title = False

    def __init__(self, records=None, senders=None, lookups=None):
        self.records = {doctype: list(rows) for doctype, rows in (records or {}).items()}
        self.senders = senders or {}
        self.lookups = lookups or {}
        self.fail_create = None

    def get_meta(self, doctype):
        return METAS[doctype]

    def doctype_exists(self, doctype):
        return doctype in METAS

    def rule_filter(self, row):
        group = getattr(row, "group", None)
        if group == "bad":
            raise ConfigError("bad_group", "group is not readable")
        return group

    def active_filter(self, meta, rule_filter):
        return rule_filter

    def _active(self, doctype, active):
        return [
            row
            for row in self.records.get(doctype, [])
            if not row.get("disabled") and (active is None or row.get("group") == active)
        ]

    def _ids(self, rows):
        return [row["name"] for row in rows][:2]

    def name_ids(self, doctype, value, active):
        return self._ids(row for row in self._active(doctype, active) if row["name"] == value)

    def title_ids(self, meta, value, active):
        title = meta.get_title_field()
        rows = self._active(meta.name, active)
        return self._ids(row for row in rows if str(row.get(title) or "").lower() == value.lower())

    def field_ids(self, doctype, fieldname, value, active):
        return self._ids(row for row in self._active(doctype, active) if row.get(fieldname) == value)

    def lookup_ids(self, doctype, value, source, active):
        return list(self.lookups.get((doctype, value), []))[:2]

    def sender_ids(self, doctype, sender, active):
        return list(self.senders.get((doctype, sender), []))[:2]

    def count(self, doctype, active):
        return len(self._active(doctype, active))

    def title_choices(self, meta, active):
        title = meta.get_title_field()
        return {row["name"]: row.get(title) or "" for row in self._active(meta.name, active)}

    def create(self, doctype, values):
        if self.fail_create == "before":
            raise ValueError("refused")
        name = f"{doctype.upper()}-{len(self.records.get(doctype, [])) + 1}"
        self.records.setdefault(doctype, []).append({"name": name, **values})
        if self.fail_create == "after":
            raise RecordWritten(RuntimeError("after insert"))
        return name

    def label(self, doctype, record_id):
        return f"{doctype} {record_id}"


def _settings(*rows, threshold=85):
    return SimpleNamespace(entity_matches=list(rows), fuzzy_match_threshold=threshold)


def _row(link_doctype, **values):
    return SimpleNamespace(link_doctype=link_doctype, **values)


SUPPLIERS = [
    {"name": "SUP-1", "title": "Acme Supplies", "tax_id": "T-1", "group": "A"},
    {"name": "SUP-2", "title": "Zenith Industries", "tax_id": "T-2", "group": "A"},
    {"name": "SUP-3", "title": "Old Acme", "tax_id": "T-3", "disabled": 1},
]


class TestMatchingOrder(unittest.TestCase):
    def setUp(self):
        self.backend = MemoryBackend({"Supplier": SUPPLIERS})

    def _resolve(self, extracted, *rows, **kwargs):
        return resolve_entities(self.backend, "Invoice", extracted, _settings(*rows), **kwargs)

    def test_exact_name_needs_no_review(self):
        res = self._resolve({"supplier": "SUP-2"})
        self.assertEqual(res.values["supplier"], "SUP-2")
        self.assertFalse(res.needs_review)

    def test_exact_title_ignores_case(self):
        res = self._resolve({"supplier": "acme supplies"})
        self.assertEqual(res.values["supplier"], "SUP-1")
        self.assertFalse(res.needs_review)

    def test_disabled_records_are_never_matched(self):
        res = self._resolve({"supplier": "Old Acme"})
        self.assertNotIn("supplier", res.values)
        self.assertIn("Supplier: no Supplier matches 'Old Acme'. Left blank.", res.notes)

    def test_title_match_with_an_identifier_pointing_elsewhere_is_kept_and_flagged(self):
        rule = _row("Supplier", identifier_fields="tax_id")
        res = self._resolve({"supplier": "Acme Supplies", "tax_id": "T-2"}, rule)
        self.assertEqual(res.values["supplier"], "SUP-1")
        self.assertIn(
            "Supplier: Supplier SUP-1 matched by title, but tax_id 'T-2' points to Supplier SUP-2. Check it.",
            res.notes,
        )

    def test_ambiguous_title_is_left_blank(self):
        self.backend.records["Supplier"].append({"name": "SUP-4", "title": "ACME SUPPLIES"})
        res = self._resolve({"supplier": "Acme Supplies"})
        self.assertNotIn("supplier", res.values)
        self.assertIn("Supplier: several Supplier records match 'Acme Supplies'. Pick one by hand.", res.notes)

    def test_identifier_is_read_through_field_map(self):
        rule = _row("Supplier", identifier_fields="tax_id", field_map='{"vat": "tax_id"}')
        res = self._resolve({"supplier": "Acme Ltd", "vat": "T-2"}, rule)
        self.assertEqual(res.values["supplier"], "SUP-2")
        self.assertIn("Supplier: Supplier SUP-2 matched by tax_id.", res.notes)
        # An exact identifier match is trusted: noted, not flagged.
        self.assertFalse(res.needs_review)

    def test_identifiers_that_disagree_are_left_blank(self):
        rule = _row("Supplier", identifier_fields="tax_id, title")
        res = self._resolve({"supplier": "Unknown", "tax_id": "T-1", "title": "Zenith Industries"}, rule)
        self.assertNotIn("supplier", res.values)
        self.assertIn("Supplier: identifiers point to different Supplier records. Pick one by hand.", res.notes)

    def test_rule_filter_narrows_every_lookup(self):
        self.backend.records["Supplier"].append({"name": "SUP-5", "title": "Beta", "group": "B"})
        res = self._resolve({"supplier": "Beta"}, _row("Supplier", group="A"))
        self.assertNotIn("supplier", res.values)

    def test_own_lookup_comes_after_identifiers(self):
        self.backend.lookups[("Supplier", "ACME-CODE")] = ["SUP-1"]
        res = self._resolve({"supplier": "ACME-CODE"})
        self.assertEqual(res.values["supplier"], "SUP-1")
        self.assertIn("Supplier: Supplier SUP-1 found by the Supplier lookup.", res.notes)
        self.assertFalse(res.needs_review)

    def test_sender_is_used_only_when_the_rule_allows_it(self):
        self.backend.senders[("Supplier", "billing@acme.example")] = ["SUP-1"]
        sender = "Acme Billing <Billing@Acme.example>"
        self.assertNotIn("supplier", self._resolve({"supplier": "Acme Inc"}, sender_email=sender).values)

        res = self._resolve({"supplier": "Acme Inc"}, _row("Supplier", match_sender_contact=1), sender_email=sender)
        self.assertEqual(res.values["supplier"], "SUP-1")
        self.assertIn("Supplier: Supplier SUP-1 matched by the sender's email. Check it.", res.notes)

    def test_two_sender_records_are_ambiguous(self):
        self.backend.senders[("Supplier", "billing@acme.example")] = ["SUP-1", "SUP-2"]
        res = self._resolve(
            {"supplier": "Acme Inc"}, _row("Supplier", match_sender_contact="1"), sender_email="billing@acme.example"
        )
        self.assertIn("Supplier: several Supplier records match the sender's email. Pick one by hand.", res.notes)

    def test_fuzzy_match_is_used_only_when_the_rule_allows_it(self):
        self.assertNotIn("supplier", self._resolve({"supplier": "Acme Supplies Inc"}).values)

        res = self._resolve({"supplier": "Acme Supplies Inc"}, _row("Supplier", fuzzy=1))
        self.assertEqual(res.values["supplier"], "SUP-1")
        self.assertIn("Supplier: Supplier SUP-1 fuzzy-matched from 'Acme Supplies Inc'. Check it.", res.notes)

    def test_fuzzy_match_is_skipped_above_the_row_cap(self):
        with mock.patch("llamaindex_edi.resolver.FUZZY_ROW_CAP", 1):
            res = self._resolve({"supplier": "Acme Supplies Inc"}, _row("Supplier", fuzzy=1))
        self.assertNotIn("supplier", res.values)

    def test_fuzzy_match_is_refused_on_a_prose_title(self):
        self.assertFalse(matching.fuzzy_title_allowed(METAS["Note"]))


class TestAutoCreate(unittest.TestCase):
    def setUp(self):
        self.backend = MemoryBackend({"Supplier": SUPPLIERS})

    def _resolve(self, extracted, rule):
        return resolve_entities(self.backend, "Invoice", extracted, _settings(rule))

    def test_creates_from_default_values_and_mapped_required_values(self):
        rule = _row("Supplier", auto_create=1, default_values='{"group": "A"}', field_map='{"vendor": "title"}')
        res = self._resolve({"supplier": "New Vendor", "vendor": "New Vendor Ltd"}, rule)
        self.assertEqual(res.values["supplier"], "SUPPLIER-4")
        self.assertEqual(res.created, [("Supplier", "SUPPLIER-4")])
        self.assertEqual(self.backend.records["Supplier"][-1]["title"], "New Vendor Ltd")
        self.assertIn("Supplier: created Supplier SUPPLIER-4 from 'New Vendor'. Check it.", res.notes)

    def test_refuses_when_a_required_value_is_missing(self):
        res = self._resolve({"supplier": "New Vendor"}, _row("Supplier", auto_create=1))
        self.assertNotIn("supplier", res.values)
        self.assertIn("Cannot create Supplier: no value for Supplier Name, Group", res.notes)

    def test_a_backend_that_fills_the_title_names_the_record_with_the_value(self):
        self.backend.create_fills_title = True
        rule = _row("Supplier", auto_create=1, default_values='{"group": "A"}')
        res = self._resolve({"supplier": "New Vendor"}, rule)
        self.assertEqual(self.backend.records["Supplier"][-1]["title"], "New Vendor")
        self.assertTrue(res.created)

    def test_a_failure_before_the_write_leaves_the_value_blank(self):
        self.backend.fail_create = "before"
        res = self._resolve(
            {"supplier": "New", "title": "New"}, _row("Supplier", auto_create=1, default_values='{"group": "A"}')
        )
        self.assertNotIn("supplier", res.values)
        self.assertFalse(res.write_failed)
        self.assertIn("Supplier: could not create Supplier from 'New' (ValueError). Left blank.", res.notes)

    def test_a_failure_after_the_write_sets_write_failed(self):
        self.backend.fail_create = "after"
        res = self._resolve(
            {"supplier": "New", "title": "New"}, _row("Supplier", auto_create=1, default_values='{"group": "A"}')
        )
        self.assertTrue(res.write_failed)
        self.assertIn("Supplier: could not create Supplier from 'New' (RuntimeError). Left blank.", res.notes)


class TestStructure(unittest.TestCase):
    def setUp(self):
        self.backend = MemoryBackend(
            {"Supplier": SUPPLIERS, "Item": [{"name": "ITEM-1", "title": "Bolt"}, {"name": "ITEM-2", "title": "Nut"}]}
        )

    def test_value_fields_are_copied_and_read_only_fields_are_not(self):
        res = resolve_entities(self.backend, "Invoice", {"bill_no": "B-1", "total": 9, "other": 1}, _settings())
        self.assertEqual(res.values, {"bill_no": "B-1"})

    def test_a_line_link_is_read_from_its_line_before_the_header(self):
        extracted = {"item": "Nut", "items": [{"item": "Bolt", "qty": 2}, {"qty": 1}, "junk"]}
        res = resolve_entities(self.backend, "Invoice", extracted, _settings())
        self.assertEqual(res.child_rows["items"], [{"item": "ITEM-1", "qty": 2}, {"item": "ITEM-2", "qty": 1}])
        self.assertIn("Line 3 was dropped: it is not an object.", res.notes)

    def test_lines_that_are_not_a_list_are_dropped(self):
        res = resolve_entities(self.backend, "Invoice", {"items": "Bolt"}, _settings())
        self.assertIn("items was dropped: expected a list of lines.", res.notes)

    def test_an_unreadable_rule_is_flagged_for_its_link_only(self):
        rule = _row("Supplier", field_map="{not json")
        res = resolve_entities(self.backend, "Invoice", {"supplier": "SUP-1", "bill_no": "B-1"}, _settings(rule))
        self.assertEqual(res.values, {"bill_no": "B-1"})
        self.assertIn(
            "Supplier: the entity match rule for Supplier is invalid (field_map is not valid JSON). Left blank.",
            res.notes,
        )

    def test_a_backend_rule_filter_error_is_a_rule_error(self):
        with self.assertRaises(ConfigError):
            link_rule(self.backend, _settings(_row("Supplier", group="bad")), "Supplier")

    def test_the_default_rule_allows_exact_matches_only(self):
        self.assertEqual(link_rule(self.backend, _settings(), "Supplier"), LinkRule())

    def test_an_unknown_target_is_flagged(self):
        res = resolve_entities(self.backend, "Nope", {"x": 1}, _settings())
        self.assertEqual(res.notes, ["Nope is not a DocType. Nothing was resolved."])

    def test_an_error_in_one_link_leaves_the_others(self):
        with mock.patch.object(self.backend, "name_ids", side_effect=RuntimeError("down")):
            res = resolve_entities(self.backend, "Invoice", {"supplier": "SUP-1", "bill_no": "B-1"}, _settings())
        self.assertEqual(res.values, {"bill_no": "B-1"})
        self.assertIn("Supplier could not be resolved (RuntimeError). Left blank.", res.notes)

    def test_resolve_entities_never_raises(self):
        with mock.patch.object(self.backend, "get_meta", side_effect=RuntimeError("down")):
            res = resolve_entities(self.backend, "Invoice", {}, _settings())
        self.assertEqual(res.notes, ["Entity resolution for Invoice failed (RuntimeError). Review needed."])


class TestMatchKeys(unittest.TestCase):
    def setUp(self):
        self.backend = MemoryBackend()
        self.doctype_rule = SimpleNamespace(included_fields="supplier, items, item", reconciliation_field=None)

    def test_identifier_and_auto_create_keys_are_requested_at_their_level(self):
        settings = _settings(
            _row("Supplier", identifier_fields="tax_id", field_map='{"vat": "tax_id"}'),
            _row("Item", auto_create=1, field_map='{"item_name": "title"}'),
        )
        keys = match_keys(self.backend, "Invoice", settings, self.doctype_rule)
        self.assertEqual(keys[""], {"vat": {"fieldtype": "Data", "label": "Tax Id", "options": None}})
        self.assertEqual(keys["items"], {"item_name": {"fieldtype": "Data", "label": "Item Name", "options": None}})

    def test_keys_supplied_by_default_values_or_named_like_writable_fields_are_left_out(self):
        settings = _settings(
            _row("Supplier", auto_create=1, default_values='{"group": "A"}', identifier_fields="bill_no")
        )
        keys = match_keys(self.backend, "Invoice", settings, self.doctype_rule)
        self.assertEqual(keys, {"": {"title": {"fieldtype": "Data", "label": "Supplier Name", "options": None}}})

    def test_an_unreadable_rule_contributes_no_keys(self):
        settings = _settings(_row("Supplier", identifier_fields="tax_id", field_map="[1]"))
        self.assertEqual(match_keys(self.backend, "Invoice", settings, self.doctype_rule), {})


if __name__ == "__main__":
    unittest.main()
