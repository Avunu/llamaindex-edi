# Design

## Why one package

The Frappe app `llamaindex_document_import` (named `llamaindex_integration` until December 2026) came first. The Odoo addon `llamaindex_document_import` was ported from it
function by function, keeping the Frappe names, so the two could be compared. Compared that way, 36% of the Frappe
code was the same code in Odoo, and another 8% differed only by Odoo's `env` parameter. Most of the remaining
difference is not in the rules but in how each framework reads and writes records. This package holds one copy of the
shared code, and grows by moving each part behind a small backend interface once the two apps agree on it.

## The line

**Here:** what is the same in both frameworks once records are reached through the backend:

- the LlamaCloud client, the only code that imports `llama_cloud`;
- the extraction schema built from a target's fields;
- reading a rule's settings, totals and blank values; fuzzy matching; which files to import; the classify
  idempotency key; safe error text.

**In each app:** everything that is the framework's:

- models, views, settings screens, translations and security;
- mail intake (Frappe's Communication and File; Odoo's mail gateway and `ir.attachment`), printers and uploads;
- background jobs, transactions, savepoints, locks and retries;
- inserting the draft record, attaching the source file and confirming it.

Nothing here imports a framework, and `tests/test_package.py` keeps it so.

## Vocabulary

The shared code speaks Frappe's vocabulary, because the Frappe app came first and Frappe's metadata needs no wrapper:
a record type is a *doctype*, and each field has a `fieldname`, a `fieldtype` from Frappe's list, a `label`,
`options` (the linked doctype of a Link or Table, the choices of a Select), `reqd` and `read_only`. A target is
*submittable* when its records start as drafts that a person confirms.

The Odoo addon describes its fields the same way (`services/meta.py` there): char is Data, many2one is Link,
one2many is Table, a model with a `draft` state is submittable, and a field that is required and has no default is
`reqd`.

## The backend

`meta.Backend` is a protocol: each app passes its own object.

```python
class Backend(Protocol):
    excluded_fieldnames: frozenset[str]  # never extracted: naming_series, amended_from / company_id
    workflow_fieldnames: frozenset[str]  # not extracted for a submittable target: status, docstatus / state

    def get_meta(self, doctype: str) -> Meta: ...
```

Each phase below adds the operations its code needs, as methods of the same protocol. An app implements a method
only once the code that calls it has moved here.

## Errors and messages

A rule setting that cannot be read raises `values.ConfigError`. Its `code` names the problem, so each app shows its
own translated message; the English text is for logs. The client raises `LlamaTransientError` (worth a retry) and
`LlamaPermanentError`; their messages never carry the API key or a response body.

## Phases

1. **Pure core** (0.1). The client, the schema builder over `Backend.get_meta`, and the pure helpers. Both apps
   import them instead of their own copies.
2. **Entity resolver** (0.2). `resolver.resolve_entities` and `resolver.match_keys`: the matching order (exact
   name, exact title, identifier fields, the doctype's own lookup, the sender's company, fuzzy title, auto-create),
   the notes for review, and the keys the schema requests for matching. An exact identifier match, or the one record
   the lookup finds, is trusted (0.4): noted, without review, so a clean draft can still be confirmed. `resolver.ResolverBackend` extends `Backend`
   with the record lookups each app already had under other names:

   | Operation | Frappe | Odoo |
   |---|---|---|
   | `name_ids`: ids whose name is the value | `get_all` on `name` | none: an id is not text |
   | `title_ids`: ids whose title equals the value, ignoring case | `frappe.qb`, `Lower(title) == value` | `search` with `=ilike` |
   | `field_ids`: ids whose identifier field equals the value | `get_all` | `search` |
   | `lookup_ids`: ids the doctype's own lookup finds | none | `_llamaindex_find()` |
   | `sender_ids`: ids of the sender's company | Contact Email, Dynamic Link | `res.partner`, `child_of` |
   | `count` and `title_choices`, for fuzzy matching | `frappe.db.count`, `get_all` | `search_count`, `search_read` |
   | `create`: a linked record | `insert`; `RecordWritten` when it failed after the write | `create` in a savepoint |
   | `label`: a record in a note | the doctype and name | the model, display name and id |

   A rule's extra filter (`rule_filter`, an Odoo domain) and the active filter (`active_filter`, Frappe's
   `disabled` check) stay opaque: the backend makes them and gets them back. A few phrases are the backend's too:
   `sender_match`, `doctype_noun`, and `create_fills_title` for a framework whose title is not always required.
3. **Pipeline** (0.3). `pipeline.process` runs one stored document through its stages: classify against the rules,
   extract the rule's fields, resolve the links, insert the draft and confirm it. It reuses a stored classification
   or extraction, waits for a LlamaCloud job whose id is stored rather than starting another, takes the file lock
   and then the doctype lock around the create stage, sends duplicates, totals mismatches and blank required values
   to review, and retries a transient failure once. `pipeline.fail_stale_documents` is the sweep. The statuses are
   the pipeline's (`queued` to `ignored`); each app stores them in its own words. `pipeline.PipelineBackend` is the
   framework's part:

   | Operation | Frappe | Odoo |
   |---|---|---|
   | the document, `set_status`, `commit`, `rollback` | Llama Document Log, `save` and `frappe.db.commit` | `llamaindex.document`, the job's own cursor |
   | `detected_key`: what the classification names | `detected_doctype` | `rule_id.code`: one model can take several kinds of document |
   | `wait` for a LlamaCloud job | block the RQ job (`wait_classify`) | read once, then postpone the queue job (`RetryableJobError`) |
   | `lock` | a redis key that outlives the job | a PostgreSQL advisory lock, until the commit |
   | `savepoint` | `llama_doc_creation`; review errors roll back the whole transaction | `cr.savepoint()` |
   | `target_backend`: whose records are read and created | the site | the import user, in the document's company |
   | `insert_draft`, `confirm` | `create_draft_document` and the File copy; no confirm | the same, then the rule's confirm method |
   | `review_errors` | `MandatoryError`, duplicate, totals | `NotNullViolation`, duplicate, totals |
   | `stale_documents`, `job_is_live` | `modified`, `is_job_enqueued` | `write_date`, `queue.job` |

   The document's own fields (`retry_count`, the job ids, `raw_extracted_json`, `content_hash`, the notes and the
   error) have the same names in both apps, so the pipeline sets them directly.

Each phase is a minor release. The apps move to it one at a time, and their own tests stay the proof that nothing
changed.

## Releases and dependencies

release-please tags `vX.Y.Z` from Conventional Commits. Before 1.0, a breaking change raises the minor version.
The apps depend on a tag from git (`llamaindex-edi @ git+https://github.com/Avunu/llamaindex-edi@vX.Y.Z`), pinned by
their lock files, until the package is published to PyPI. It supports Python 3.10 (Odoo 18's floor) to 3.14 (Frappe
16's).
