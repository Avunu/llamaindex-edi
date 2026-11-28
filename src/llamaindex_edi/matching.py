# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""The rules for matching an extracted value to an existing record that need no database."""

import re
from collections.abc import Mapping
from email.utils import parseaddr
from typing import Any

from rapidfuzz import fuzz, process, utils

from .values import text

DEFAULT_FUZZY_THRESHOLD = 85

# Fuzzy matching reads every candidate title. Above this many active records it is skipped.
FUZZY_ROW_CAP = 5000

# A title of these fieldtypes is prose, and is never fuzzy matched.
TEXT_TITLE_FIELDTYPES = frozenset({"Long Text", "Text", "Text Editor"})

_TOKEN_RE = re.compile(r"\w+")


def best_fuzzy_match(query: str, choices: Mapping[Any, str], threshold: int) -> Any | None:
    """Return the key of the best choice whose WRatio score meets threshold, or None.

    The match is rejected when the identifying tokens of query and the matched choice differ. Identifying tokens are
    those containing a digit, and single letters such as the A in "Warehouse A". So "Widget 10mm" does not match
    "Widget 100mm", and "Warehouse A" does not match "Warehouse B". Only the single best candidate is checked, so a
    rejected best candidate returns None even when a weaker candidate would pass. That is the conservative outcome.
    """
    if not query or not choices:
        return None
    keys = list(choices)
    best = process.extractOne(
        query,
        [choices[key] or "" for key in keys],
        scorer=fuzz.WRatio,
        processor=utils.default_process,
        score_cutoff=threshold,
    )
    if best is None:
        return None
    matched_text, _score, index = best
    if identifying_tokens(query) != identifying_tokens(matched_text):
        return None
    return keys[index]


def identifying_tokens(value: str) -> list[str]:
    """The tokens of value that tell two similar names apart: those with a digit, and single letters."""
    return sorted(
        token for token in _TOKEN_RE.findall(value.lower()) if len(token) == 1 or any(char.isdigit() for char in token)
    )


def fuzzy_title_allowed(meta: Any) -> bool:
    """False when the title field holds prose (Text Editor, Text or Long Text). A title field that is not a field of
    the doctype, such as Frappe's name, is allowed.
    """
    docfield = meta.get_field(meta.get_title_field())
    return docfield is None or docfield.fieldtype not in TEXT_TITLE_FIELDTYPES


def sender_address(sender_email: str | None) -> str:
    """The lowercased address in sender_email, which may carry a display name, or "" when there is none."""
    value = text(sender_email)
    if not value:
        return ""
    return (parseaddr(value)[1] or "").strip().lower()


def key_spec(linked_meta: Any, fieldname: str) -> dict[str, Any]:
    """Fieldtype, label and options of the linked field a match key fills. A field that is not found has no
    fieldtype.
    """
    docfield = linked_meta.get_field(fieldname)
    if docfield is None:
        return {"fieldtype": None, "label": fieldname, "options": None}
    return {
        "fieldtype": docfield.fieldtype,
        "label": docfield.label or fieldname,
        "options": docfield.options,
    }
