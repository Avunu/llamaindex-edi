# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Resolve the Link fields of an extraction to existing records, or create them, through a ResolverBackend.

Each Link value is matched against its linked doctype in this order: exact name, exact title (ignoring case),
identifier fields, the linked doctype's own lookup, the sender's company, a fuzzy match on the title, then
auto-create. The rule for each linked doctype is its entity match row in the settings. A linked doctype with no row
gets the exact matches and its own lookup only. Nothing here names a particular doctype or framework.

An exact match is trusted: by name, by title, by an identifier field, or the one record the linked doctype's own
lookup finds. An identifier or lookup match gets a note, without review. A value accepted any other way (the
sender's company, a fuzzy match, auto-create, or identifiers that disagree with the name) gets a note and sets
needs_review, so a person confirms it before the draft is used. A value that matches nothing is left blank and
flagged. resolve_entities runs inside the savepoint the app opens; the backend decides how a created record is
protected.
"""

from collections import ChainMap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import schema
from .matching import DEFAULT_FUZZY_THRESHOLD, FUZZY_ROW_CAP, best_fuzzy_match, fuzzy_title_allowed, key_spec
from .matching import sender_address as _sender_address
from .meta import Backend, Meta
from .values import VALUE_FIELDTYPES, ConfigError, is_blank, json_object, parse_fieldnames
from .values import text as _text


class RecordWritten(Exception):
    """Raised by ResolverBackend.create when the record was written before the create failed.

    That row is inside the app's savepoint and the resolver cannot remove it, so Resolution.write_failed is set and
    the app rolls back the whole draft. error is the original exception.
    """

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


class ResolverBackend(Backend, Protocol):
    """What the resolver reads and writes through a framework. Record ids are the framework's: Frappe names, Odoo ids.

    active is the backend's own filter for the records a rule may match, made by active_filter and passed back
    unchanged. Every lookup returns at most two ids, which is enough to tell one match from several.
    """

    # How a note names a match on the sender: "the sender's Contact" (Frappe), "the sender's email" (Odoo).
    sender_match: str
    # How a note names a record type: "DocType" (Frappe), "model" (Odoo).
    doctype_noun: str
    # True when auto-create names the record with the value when the rule gives no title, because the framework
    # does not always mark the title required (Odoo's res.partner).
    create_fills_title: bool

    def doctype_exists(self, doctype: str) -> bool: ...

    def rule_filter(self, row: Any) -> Any:
        """The extra filter an entity match row sets, such as an Odoo domain, or None. Raises ConfigError."""
        ...

    def active_filter(self, meta: Meta, rule_filter: Any) -> Any:
        """The records of meta's doctype that may be matched: not disabled or archived, and within rule_filter."""
        ...

    def name_ids(self, doctype: str, value: str, active: Any) -> list[Any]:
        """Ids whose name (the framework's own key) is value. Empty when names are not text."""
        ...

    def title_ids(self, meta: Meta, value: str, active: Any) -> list[Any]:
        """Ids whose title equals value, ignoring case. Empty when the title is the name or the id."""
        ...

    def field_ids(self, doctype: str, fieldname: str, value: str, active: Any) -> list[Any]:
        """Ids whose fieldname equals value exactly."""
        ...

    def lookup_ids(self, doctype: str, value: str, source: Mapping[str, Any], active: Any) -> list[Any]:
        """Ids the doctype's own lookup finds for value, such as a vendor's product code, or empty."""
        ...

    def sender_ids(self, doctype: str, sender: str, active: Any) -> list[Any]:
        """Ids of the records that belong to the company of the contact whose email is sender."""
        ...

    def count(self, doctype: str, active: Any) -> int: ...

    def title_choices(self, meta: Meta, active: Any) -> dict[Any, str]:
        """Every active record's id and title, for fuzzy matching. Empty when there is no title to compare."""
        ...

    def create(self, doctype: str, values: dict[str, Any]) -> Any:
        """Create a record and return its id. Raises RecordWritten when it failed after the record was written."""
        ...

    def label(self, doctype: str, record_id: Any) -> str:
        """How a note names a record, such as "Supplier SUP-0001" or "res.partner Acme (#7)"."""
        ...


@dataclass
class Resolution:
    values: dict[str, Any] = field(default_factory=dict)
    child_rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    needs_review: bool = False
    created: list[tuple[str, Any]] = field(default_factory=list)
    # Set when a linked record was written and then failed. The app rolls back the whole draft.
    write_failed: bool = False


@dataclass(frozen=True)
class LinkRule:
    """The entity match rule for one linked doctype. The default rule has no row and allows exact matches only."""

    identifier_fields: tuple[str, ...] = ()
    fuzzy: bool = False
    auto_create: bool = False
    match_sender_contact: bool = False
    # Linked fieldname to the extracted key that fills it. field_map is stored the other way round.
    extracted_keys: Mapping[str, str] = field(default_factory=dict)
    default_values: Mapping[str, Any] = field(default_factory=dict)
    # The backend's rule_filter for the row, such as an Odoo domain.
    filter: Any = None


def resolve_entities(
    backend: ResolverBackend,
    target_doctype: str,
    extracted: Mapping[str, Any] | None,
    settings: Any,
    *,
    sender_email: str | None = None,
) -> Resolution:
    """Resolve every Link field of target_doctype and of its Table rows. Never raises.

    settings has entity_matches (rows with link_doctype, identifier_fields, fuzzy, auto_create,
    match_sender_contact, field_map and default_values) and fuzzy_match_threshold. sender_email is the sender's
    address, with or without a display name. May create linked records when their rule allows it.
    """
    res = Resolution()
    try:
        _resolve_into(backend, target_doctype, extracted or {}, settings, res, sender_email=sender_email)
    except Exception as exc:
        _flag(res, f"Entity resolution for {target_doctype} failed ({type(exc).__name__}). Review needed.")
    return res


def link_rule(backend: ResolverBackend, settings: Any, linked: str) -> LinkRule:
    """The rule of the entity match row for linked, or the default rule. Raises ConfigError for unreadable JSON."""
    row = next(
        (
            row
            for row in (getattr(settings, "entity_matches", None) or [])
            if getattr(row, "link_doctype", None) == linked
        ),
        None,
    )
    if row is None:
        return LinkRule()
    field_map = json_object(getattr(row, "field_map", None), "field_map")
    return LinkRule(
        identifier_fields=parse_fieldnames(getattr(row, "identifier_fields", None)),
        fuzzy=_checked(getattr(row, "fuzzy", 0)),
        auto_create=_checked(getattr(row, "auto_create", 0)),
        match_sender_contact=_checked(getattr(row, "match_sender_contact", 0)),
        extracted_keys={linked_field: extracted for extracted, linked_field in field_map.items()},
        default_values=json_object(getattr(row, "default_values", None), "default_values"),
        filter=backend.rule_filter(row),
    )


def match_keys(
    backend: ResolverBackend, target_doctype: str, settings: Any, doctype_rule: Any = None
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the extracted keys that the resolver reads to match linked records, by level.

    The key "" is the header level. Any other key is a Table fieldname of the target, and its inner dict holds the keys
    for that Table's rows. Each inner dict maps an extracted key to {"fieldtype", "label", "options"}, taken from the
    linked doctype field that the key fills. A header Link is read from the header. A child Link is read from its row
    first, and then from the header when the header holds the same key. Its key is requested at the row level only.

    doctype_rule is the target's rule, whose included_fields and reconciliation_field select the target schema. Only a
    Link that is in that schema at its level contributes keys, because the resolver matches a Link only when its own
    value was extracted. For each such Link, the keys are the identifier fields of the linked doctype's rule. When the
    rule allows auto-create, they also include the required value fields that its default_values do not supply. A key
    already in the target schema at its level is left out. So is a key named like a writable field of that level,
    because the resolver would write the key's value into that field. A linked doctype whose rule cannot be read
    contributes no keys, and the resolver flags that rule when it reads the link. This reads metadata only.
    """
    meta = backend.get_meta(target_doctype)
    existing = schema.target_properties(
        backend,
        target_doctype,
        schema.parse_included_fields(getattr(doctype_rule, "included_fields", None)),
        reconciliation_field=getattr(doctype_rule, "reconciliation_field", None) or None,
    )

    levels: dict[str, dict[str, dict[str, Any]]] = {"": {}}
    header_exclude = set(existing) | _writable_fieldnames(meta)
    for docfield in meta.fields:
        if docfield.fieldtype == "Link" and not docfield.read_only and docfield.fieldname in existing:
            _collect_link_keys(backend, levels[""], docfield.options, settings, exclude=header_exclude)
        elif docfield.fieldtype == "Table" and docfield.fieldname in existing and docfield.options:
            row_properties = existing[docfield.fieldname]["items"]["properties"]
            child_meta = backend.get_meta(docfield.options)
            row_exclude = set(row_properties) | _writable_fieldnames(child_meta)
            bucket = levels.setdefault(docfield.fieldname, {})
            for child in child_meta.fields:
                if child.fieldtype == "Link" and not child.read_only and child.fieldname in row_properties:
                    _collect_link_keys(backend, bucket, child.options, settings, exclude=row_exclude)
    return {level: keys for level, keys in levels.items() if keys}


def _checked(value: Any) -> bool:
    """A check setting's truth: 1, "1" and True are set; 0, "0", "", None and text that is not a number are not."""
    try:
        return bool(int(float(value or 0)))
    except (TypeError, ValueError):
        return False


def _flag(res: Resolution, note: str) -> None:
    res.notes.append(note)
    res.needs_review = True


def _ambiguous(res: Resolution, where: str, doctype: str, what: str) -> None:
    _flag(res, f"{where}: several {doctype} records match {what}. Pick one by hand.")


def _fuzzy_threshold(settings: Any) -> int:
    try:
        threshold = int(float(getattr(settings, "fuzzy_match_threshold", None) or 0))
    except (TypeError, ValueError):
        threshold = 0
    return threshold or DEFAULT_FUZZY_THRESHOLD


def _identifier_hits(
    backend: ResolverBackend, doctype: str, rule: LinkRule, source: Mapping[str, Any], active: Any
) -> list[tuple[str, str, list[Any]]]:
    """For each identifier field with a value in source: (fieldname, value, ids that match it exactly)."""
    hits = []
    for fieldname in rule.identifier_fields:
        value = _text(source.get(rule.extracted_keys.get(fieldname, fieldname)))
        if value:
            hits.append((fieldname, value, backend.field_ids(doctype, fieldname, value, active)))
    return hits


def _fuzzy_match(backend: ResolverBackend, meta: Meta, value: str, active: Any, settings: Any, doctype: str) -> Any:
    if not fuzzy_title_allowed(meta):
        return None
    if backend.count(doctype, active) > FUZZY_ROW_CAP:
        return None
    return best_fuzzy_match(value, backend.title_choices(meta, active), _fuzzy_threshold(settings))


def _is_missing(docfield: Any, value: Any) -> bool:
    """A value is missing when is_blank says so. Check fields are never missing."""
    if docfield.fieldtype == "Check":
        return False
    return is_blank(docfield.fieldtype, value)


def _auto_create(
    backend: ResolverBackend,
    doctype: str,
    meta: Meta,
    rule: LinkRule,
    source: Mapping[str, Any],
    res: Resolution,
    *,
    where: str,
    value: str,
) -> Any:
    """Create a record from default_values and the extracted values of the required fields, if all are present."""
    values = dict(rule.default_values)
    if backend.create_fills_title:
        # The value names the record, so it is the new record's title unless the rule says otherwise.
        title_field = meta.get_title_field()
        if meta.get_field(title_field) is not None and is_blank(None, values.get(title_field)):
            values[title_field] = source.get(rule.extracted_keys.get(title_field, title_field)) or value
    missing: list[str] = []
    for docfield in meta.fields:
        if not docfield.reqd or docfield.fieldtype not in VALUE_FIELDTYPES:
            continue
        fieldname = docfield.fieldname
        if _is_missing(docfield, values.get(fieldname)):
            values[fieldname] = source.get(rule.extracted_keys.get(fieldname, fieldname))
        if _is_missing(docfield, values.get(fieldname)):
            missing.append(docfield.label or fieldname)
    if missing:
        _flag(res, f"Cannot create {doctype}: no value for {', '.join(missing)}")
        return None
    try:
        record_id = backend.create(doctype, values)
    except Exception as exc:
        error = exc.error if isinstance(exc, RecordWritten) else exc
        if isinstance(exc, RecordWritten):
            res.write_failed = True
        _flag(res, f"{where}: could not create {doctype} from '{value}' ({type(error).__name__}). Left blank.")
        return None
    res.created.append((doctype, record_id))
    _flag(res, f"{where}: created {backend.label(doctype, record_id)} from '{value}'. Check it.")
    return record_id


def _check_identifiers_agree(
    backend: ResolverBackend,
    doctype: str,
    match: Any,
    rule: LinkRule,
    source: Mapping[str, Any],
    active: Any,
    res: Resolution,
    where: str,
    *,
    how: str,
) -> None:
    """Flag review when an identifier points to a different record than the exact name or title match."""
    for fieldname, value, ids in _identifier_hits(backend, doctype, rule, source, active):
        others = [record_id for record_id in ids if record_id != match]
        if others:
            _flag(
                res,
                f"{where}: {backend.label(doctype, match)} matched {how}, but {fieldname} '{value}' points to "
                f"{backend.label(doctype, others[0])}. Check it.",
            )


def _match_link(
    backend: ResolverBackend,
    doctype: str,
    value: str,
    settings: Any,
    res: Resolution,
    *,
    source: Mapping[str, Any],
    sender: str,
    where: str,
) -> Any:
    """Return the id of the record that value resolves to, or None. Appends notes and flags to res."""
    if not backend.doctype_exists(doctype):
        _flag(res, f"{where}: {doctype} is not a {backend.doctype_noun}. Left blank.")
        return None

    meta = backend.get_meta(doctype)
    rule = link_rule(backend, settings, doctype)
    active = backend.active_filter(meta, rule.filter)

    # Step 1: exact name. A name that matches but disagrees with an identifier is flagged, and the name is kept.
    named = backend.name_ids(doctype, value, active)
    if named:
        _check_identifiers_agree(backend, doctype, named[0], rule, source, active, res, where, how="by name")
        return named[0]

    # Step 2: exact title, ignoring case. Several matches are ambiguous. An identifier that points elsewhere is flagged.
    titled = backend.title_ids(meta, value, active)
    if len(titled) > 1:
        _ambiguous(res, where, doctype, f"'{value}'")
        return None
    if titled:
        _check_identifiers_agree(backend, doctype, titled[0], rule, source, active, res, where, how="by title")
        return titled[0]

    # Step 3: identifier fields, each compared exactly. Records that differ across identifiers are ambiguous. A match
    # that every identifier agrees on is trusted: it is noted, not flagged, so a clean draft can still be confirmed.
    hits = _identifier_hits(backend, doctype, rule, source, active)
    for fieldname, ident_value, ids in hits:
        if len(ids) > 1:
            _ambiguous(res, where, doctype, f"{fieldname} '{ident_value}'")
            return None
    matched = [(fieldname, ids[0]) for fieldname, _value, ids in hits if ids]
    if len({record_id for _fieldname, record_id in matched}) > 1:
        _flag(res, f"{where}: identifiers point to different {doctype} records. Pick one by hand.")
        return None
    if matched:
        fieldname, record_id = matched[0]
        res.notes.append(f"{where}: {backend.label(doctype, record_id)} matched by {fieldname}.")
        return record_id

    # Step 4: the linked doctype's own lookup, such as a vendor's product code. A single exact match is trusted too.
    found = backend.lookup_ids(doctype, value, source, active)
    if len(found) > 1:
        _ambiguous(res, where, doctype, f"'{value}' in the {doctype} lookup")
        return None
    if found:
        res.notes.append(f"{where}: {backend.label(doctype, found[0])} found by the {doctype} lookup.")
        return found[0]

    # Step 5: the company of the sender's contact, when the rule allows it.
    if rule.match_sender_contact and sender:
        parties = backend.sender_ids(doctype, sender, active)
        if len(parties) > 1:
            _ambiguous(res, where, doctype, backend.sender_match)
            return None
        if parties:
            _flag(res, f"{where}: {backend.label(doctype, parties[0])} matched by {backend.sender_match}. Check it.")
            return parties[0]

    # Step 6: fuzzy match on the title, when the rule allows it.
    if rule.fuzzy:
        match = _fuzzy_match(backend, meta, value, active, settings, doctype)
        if match:
            _flag(res, f"{where}: {backend.label(doctype, match)} fuzzy-matched from '{value}'. Check it.")
            return match

    # Step 7: auto-create, when the rule allows it. Otherwise the value is dropped.
    if rule.auto_create:
        return _auto_create(backend, doctype, meta, rule, source, res, where=where, value=value)
    _flag(res, f"{where}: no {doctype} matches '{value}'. Left blank.")
    return None


def _resolve_link(
    backend: ResolverBackend,
    docfield: Any,
    source: Mapping[str, Any],
    settings: Any,
    res: Resolution,
    *,
    sender: str,
    prefix: str,
) -> Any:
    linked = docfield.options
    value = _text(source.get(docfield.fieldname))
    if not linked or not value:
        return None
    where = f"{prefix}{docfield.label or docfield.fieldname}"
    try:
        return _match_link(backend, linked, value, settings, res, source=source, sender=sender, where=where)
    except ConfigError as exc:
        _flag(res, f"{where}: the entity match rule for {linked} is invalid ({exc}). Left blank.")
    except Exception as exc:
        _flag(res, f"{where} could not be resolved ({type(exc).__name__}). Left blank.")
    return None


def _resolve_fields(
    backend: ResolverBackend,
    meta: Meta,
    values_source: Mapping[str, Any],
    link_source: Mapping[str, Any],
    settings: Any,
    res: Resolution,
    *,
    sender: str,
    prefix: str,
) -> dict[str, Any]:
    """Copy the extracted values of the value fields, and resolve the Link fields from link_source."""
    values: dict[str, Any] = {}
    for docfield in meta.fields:
        if docfield.read_only:
            continue
        if docfield.fieldtype == "Link":
            linked = _resolve_link(backend, docfield, link_source, settings, res, sender=sender, prefix=prefix)
            if linked:
                values[docfield.fieldname] = linked
        elif docfield.fieldtype in VALUE_FIELDTYPES:
            value = values_source.get(docfield.fieldname)
            if value is not None and value != "":
                values[docfield.fieldname] = value
    return values


def _resolve_rows(
    backend: ResolverBackend,
    child_meta: Meta,
    rows: Sequence[Any],
    parent: Mapping[str, Any],
    settings: Any,
    res: Resolution,
    *,
    sender: str,
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            _flag(res, f"Line {index} was dropped: it is not an object.")
            continue
        try:
            # A Link value in a line comes from the line. The parent fills in only what the line leaves out.
            link_source = ChainMap(dict(row), dict(parent))
            resolved.append(
                _resolve_fields(
                    backend, child_meta, row, link_source, settings, res, sender=sender, prefix=f"Line {index}: "
                )
            )
        except Exception as exc:
            _flag(res, f"Line {index} was dropped ({type(exc).__name__}). Review needed.")
    return resolved


def _resolve_into(
    backend: ResolverBackend,
    target_doctype: str,
    extracted: Mapping[str, Any],
    settings: Any,
    res: Resolution,
    *,
    sender_email: str | None,
) -> None:
    if not backend.doctype_exists(target_doctype):
        _flag(res, f"{target_doctype} is not a {backend.doctype_noun}. Nothing was resolved.")
        return

    meta = backend.get_meta(target_doctype)
    sender = _sender_address(sender_email)
    res.values.update(_resolve_fields(backend, meta, extracted, extracted, settings, res, sender=sender, prefix=""))

    for table in meta.fields:
        if table.fieldtype != "Table" or not table.options:
            continue
        rows = extracted.get(table.fieldname) or []
        if not isinstance(rows, list):
            _flag(res, f"{table.label or table.fieldname} was dropped: expected a list of lines.")
            continue
        child_meta = backend.get_meta(table.options)
        res.child_rows[table.fieldname] = _resolve_rows(
            backend, child_meta, rows, extracted, settings, res, sender=sender
        )


def _writable_fieldnames(meta: Meta) -> set[str]:
    """The fieldnames of meta that are not read-only. The resolver can write a value into each of them."""
    return {docfield.fieldname for docfield in meta.fields if not docfield.read_only}


def _collect_link_keys(
    backend: ResolverBackend,
    bucket: dict[str, dict[str, Any]],
    linked: str | None,
    settings: Any,
    *,
    exclude: set[str],
) -> None:
    """Add to bucket the keys that resolving one Link to linked reads, except those in exclude or already in bucket."""
    if not linked:
        return
    try:
        rule = link_rule(backend, settings, linked)
    except ConfigError:
        return
    if not rule.identifier_fields and not rule.auto_create:
        return
    if not backend.doctype_exists(linked):
        return

    linked_meta = backend.get_meta(linked)
    fieldnames = list(rule.identifier_fields)
    if rule.auto_create:
        fieldnames += [
            docfield.fieldname
            for docfield in linked_meta.fields
            if docfield.reqd
            and docfield.fieldtype in VALUE_FIELDTYPES
            and _is_missing(docfield, rule.default_values.get(docfield.fieldname))
        ]
    for fieldname in fieldnames:
        key = rule.extracted_keys.get(fieldname, fieldname)
        if key in exclude:
            continue
        spec = key_spec(linked_meta, fieldname)
        if key not in bucket:
            bucket[key] = spec
        elif bucket[key]["fieldtype"] != spec["fieldtype"]:
            # Two linked fields read this key with different types, and one schema type cannot serve both. Text is
            # used, and each link compares the text with its own field.
            bucket[key] = {"fieldtype": "Data", "label": bucket[key]["label"], "options": None}
