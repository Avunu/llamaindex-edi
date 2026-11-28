# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""What the shared code reads about a framework's models, and the backend that supplies it.

The shared code speaks Frappe's vocabulary: a model is a doctype, and each field has a fieldname, a fieldtype
from Frappe's list (Data, Link, Table, Currency, ...), a label, options (the linked doctype of a Link or Table,
the choices of a Select), reqd and read_only. Frappe's own metadata already has this shape. Another framework
describes its fields the same way: the Odoo addon maps char to Data, many2one to Link, one2many to Table, and
so on.

Meta and Backend are protocols, so a framework passes its own objects: frappe.get_meta's Meta needs no wrapper.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

# Fieldtype groups the shared rules select on.
TABLE_FIELDTYPES = frozenset({"Table"})
LINK_FIELDTYPES = frozenset({"Link"})
NUMERIC_FIELDTYPES = frozenset({"Int", "Long Int", "Float", "Currency", "Percent"})


class DocField(Protocol):
    """One field of a doctype."""

    fieldname: str
    fieldtype: str
    label: str | None
    options: str | None
    reqd: Any
    read_only: Any


class Meta(Protocol):
    """The fields of one doctype, and the flags the shared rules read."""

    fields: Sequence[Any]
    # A target whose records start as drafts that a person confirms: Frappe's submittable doctypes, Odoo's
    # models with a draft state.
    is_submittable: Any

    def get_field(self, fieldname: str) -> Any | None: ...

    def get_title_field(self) -> str: ...


class Backend(Protocol):
    """What a framework gives the shared code.

    excluded_fieldnames are never extracted from a document, whatever the target: fields the framework fills
    itself, such as Frappe's naming_series and amended_from, or the company, which comes from the importing
    user and never from the document. workflow_fieldnames are owned by the workflow of a submittable target,
    such as Frappe's status and docstatus or Odoo's state; a target that is not submittable keeps them.
    """

    excluded_fieldnames: frozenset[str]
    workflow_fieldnames: frozenset[str]

    def get_meta(self, doctype: str) -> Meta:
        """The Meta of doctype. Raises an error of the framework's choice when doctype does not exist."""
        ...


@dataclass(frozen=True)
class Field:
    """A ready-made DocField, for a backend that builds its fields itself, and for tests."""

    fieldname: str
    fieldtype: str = "Data"
    label: str | None = None
    options: str | None = None
    reqd: bool = False
    read_only: bool = False
    search_index: bool = False
    unique: bool = False
