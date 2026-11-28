# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Reading a rule's settings and an extraction's values. Pure: nothing here reads a database."""

import html
import json
import math
import re
from collections.abc import Mapping
from typing import Any

# Fieldtypes that hold one scalar value a duplicate key can compare. Table fields are not listed. Text fields are not
# listed either: a key lookup needs a search index, and Frappe refuses one on them.
KEY_FIELDTYPES = ("Data", "Link", "Select", "Int", "Float", "Currency", "Percent", "Date")

# Fieldtypes a reconciliation total can have.
RECONCILIATION_FIELDTYPES = frozenset({"Currency", "Float", "Int", "Long Int", "Percent"})

# Only these fieldtypes are copied from extracted data. Layout, table, attachment, password and dynamic link fields are
# never copied, which matches the schema builder.
VALUE_FIELDTYPES = frozenset(
    {
        "Check",
        "Currency",
        "Data",
        "Date",
        "Datetime",
        "Float",
        "Int",
        "Link",
        "Long Int",
        "Long Text",
        "Percent",
        "Select",
        "Small Text",
        "Text",
        "Text Editor",
    }
)

# A number with thousands separators in groups of three, such as 1,234,567.50. Any other comma is not read.
THOUSANDS_RE = re.compile(r"[+-]?\d{1,3}(,\d{3})+(\.\d*)?")

_TAG_RE = re.compile(r"<[^>]*>")


class ConfigError(ValueError):
    """A rule's setting cannot be read. code names the problem, so an app can show its own translated message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def parse_fieldnames(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated fieldname list. Whitespace is stripped, blank parts are dropped, the order is kept."""
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_duplicate_key_fields(raw: str | None) -> tuple[str, ...]:
    """Split the rule's comma-separated duplicate_key_fields into fieldnames. Delegates to parse_fieldnames."""
    return parse_fieldnames(raw)


def parse_default_values(raw: str | None) -> dict[str, Any]:
    """Parse the rule's default_values JSON object. None and blank input give {}.

    Raises ConfigError with code "default_values_not_json" when the text is not valid JSON, and
    "default_values_not_object" when the JSON is not an object.
    """
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError("default_values_not_json", "Default Values is not valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ConfigError("default_values_not_object", "Default Values must be a JSON object.")
    return parsed


def json_object(raw: Any, label: str) -> dict[str, Any]:
    """Read a setting that holds a JSON object, or is already a mapping. None and "" give {}.

    Raises ConfigError with code "not_json" or "not_object", naming label in the message.
    """
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError("not_json", f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ConfigError("not_object", f"{label} must be a JSON object")
    return value


def parse_total(value: Any) -> float | None:
    """Return the extracted total as a finite number, or None when it does not read as one.

    Commas are taken as thousands separators only when they group digits in threes, so "1,234.50" reads as 1234.5. A
    comma anywhere else, such as the decimal comma of "1.234,50", is not read, because it would give a wrong number.
    Booleans, lists, blank text, NaN and infinity are not totals.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str):
        value = value.strip()
        if "," in value and not THOUSANDS_RE.fullmatch(value):
            return None
        value = value.replace(",", "")
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def strip_html(text: str) -> str:
    """The text of an HTML fragment: tags removed and entities decoded."""
    return html.unescape(_TAG_RE.sub("", text)).replace("\xa0", " ")


def is_blank(fieldtype: str | None, value: Any) -> bool:
    """True when value counts as not set for a field of fieldtype.

    None, blank text and an empty list are blank. Text Editor text that holds only HTML, such as "<p><br></p>", is
    blank too. The creator uses this for default values, and the resolver uses it for required values, so both agree.
    """
    if isinstance(value, str):
        text = strip_html(value) if fieldtype == "Text Editor" else value
        return not text.strip()
    return value is None or value == []


def text(value: Any) -> str:
    """value as stripped text; None gives ""."""
    return "" if value is None else str(value).strip()


def schema_values(data: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Keep only the top-level keys that the schema asked for. Any other key is dropped before resolution."""
    allowed = schema.get("properties", {})
    return {key: value for key, value in data.items() if key in allowed}


def requested_only(values: Mapping[str, Any], requested: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the header values the target requested. A Table keeps only the columns that its rows requested.

    requested is schema.target_properties, which has no match keys. A value that only a match key asked for is
    therefore dropped, whether it comes from the extraction or from the resolver's output.
    """
    kept: dict[str, Any] = {}
    for key, value in values.items():
        schema = requested.get(key)
        if schema is None:
            continue
        if schema.get("type") == "array" and isinstance(value, list):
            columns = schema["items"]["properties"]
            value = [{k: v for k, v in row.items() if k in columns} if isinstance(row, dict) else row for row in value]
        kept[key] = value
    return kept
