## Checks before you push

CI runs the same checks you can run here. Run them while you work, not after CI fails.

1. **After editing files**, run the hooks: `prek run --all-files`. Formatters rewrite files; read
   the result, then run it again until it passes. `prek install --hook-type pre-commit
   --hook-type commit-msg` installs them as git hooks.
2. **Run the tests** on the oldest and the newest Python CI tests:
   `uv run --python 3.10 --group test pytest` and `uv run --python 3.14 --group test pytest`.
3. **Commit messages and pull request titles** are Conventional Commits: `type(scope): subject`.
   Allowed types and scopes are in `committed.toml`; a scope names a module. Never skip the
   commit hook with `--no-verify`.
4. **Do not change versions or the changelog by hand.** release-please owns
   `.release-please-manifest.json`, `CHANGELOG.md` and `__version__` in
   `src/llamaindex_edi/__init__.py`, the only place the version is written (`pyproject.toml`
   declares it dynamic, so `uv.lock` does not record it).
5. **Keep it framework-free.** Nothing here imports Frappe or Odoo (`tests/test_package.py`).
   Read [DESIGN.md](DESIGN.md) before moving code here from an app.
6. **After changing a workflow**, run `gh actions-lock` to update `.github/workflows/actions.lock`.
