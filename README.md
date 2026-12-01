# llamaindex-edi

The framework-free core of Avunu's document import: one email address (or printer, or upload) receives business
documents, [LlamaCloud](https://cloud.llamaindex.ai) classifies each one against a list of rules and extracts the
fields of the record type the matching rule names, and the ERP creates a draft record from what was extracted.

Two apps share this package:

| App | Framework | Repository |
|---|---|---|
| `llamaindex_document_import` | Frappe 16 / ERPNext | [Avunu/llamaindex_document_import](https://github.com/Avunu/llamaindex_document_import) |
| `llamaindex_document_import` | Odoo 18 | [Avunu/edi-addons](https://github.com/Avunu/edi-addons) |

Each app owns its models, views, mail intake, background jobs and transactions. This package owns what is the same in
both: the LlamaCloud client, the extraction schema built from a record type's fields, and the rules for reading
settings, matching values and keeping errors safe to store. [DESIGN.md](DESIGN.md) sets out where the line is and
what moves here next.

## Modules

| Module | What it holds |
|---|---|
| `llamaindex_edi.client` | The only code that talks to LlamaCloud (`llama-cloud` 2.x): upload, start, poll and wait for classify and extract jobs, with errors mapped to transient and permanent. |
| `llamaindex_edi.meta` | The `Backend` and `Meta` protocols a framework implements, and the fieldtype groups. |
| `llamaindex_edi.schema` | The JSON Schema LlamaCloud extracts, built from a target's fields through the backend. |
| `llamaindex_edi.values` | Rule settings (field lists, default values), totals, blank values, the values a schema requested. |
| `llamaindex_edi.matching` | Fuzzy matching with identifying tokens, sender addresses, match key specs. |
| `llamaindex_edi.files` | Which files are worth importing. |
| `llamaindex_edi.pipeline` | The classify idempotency key, and tracebacks stripped of secrets and payloads. |

## Using it

```python
from llamaindex_edi import client, schema


class FrappeBackend:
    excluded_fieldnames = frozenset({"naming_series", "amended_from"})
    workflow_fieldnames = frozenset({"status", "docstatus"})

    def get_meta(self, doctype):
        return frappe.get_meta(doctype)


properties = schema.build_json_schema_for_doctype(FrappeBackend(), "Purchase Invoice", ["supplier", "items"])
job_id = client.start_extract(api_key, properties, file_id)
```

Until it is published to PyPI, an app depends on it from git, pinned by its lock file:

```toml
dependencies = ["llamaindex-edi @ git+https://github.com/Avunu/llamaindex-edi@v0.1.0"]
```

## Development

```sh
uv run --group test pytest        # the tests, on the default interpreter
uv run --python 3.10 --group test pytest
prek install --hook-type pre-commit --hook-type commit-msg
prek run --all-files              # ruff, ruff-format and the file checks CI runs
```

Commit messages are [Conventional Commits](https://www.conventionalcommits.org), checked by
[committed](https://github.com/crate-ci/committed) (`committed.toml`). release-please derives the version and
`CHANGELOG.md` from them.

## License

MIT. See [LICENSE](LICENSE).
