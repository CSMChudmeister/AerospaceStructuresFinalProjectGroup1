# Git workflow (follows addyosmani/agent-skills `git-workflow-and-versioning`)

- `main` is always green and deployable. Nobody pushes to it; everything arrives by PR with 1 approval and passing CI.
- Branches: `feat/<module>-<short>` , `fix/<module>-<short>`, `docs/<short>`. Keep them short-lived (days, not weeks). Rebase on `main` daily: `git pull --rebase origin main`.
- Commits: small, atomic, imperative, conventional prefix: `feat(solver): assemble global K via COO`.
- One PR = one task ID (e.g. X3). Link the issue (`Closes #12`). Keep PRs < ~400 changed lines.
- Reviews: the module's owner writes code; a *different* person reviews. Reviewer checks: correctness, tests, units/shapes in docstrings, no cross-module edits, simplicity.
- Contract changes (`core/types.py`): open an issue labelled `contract-change`, all 4 approve, then Kaden merges alone in a dedicated PR so others can rebase.

## Definition of Done (every PR)
- [ ] Tests written first and passing (`pytest -q -m "not gui"`), incl. a hand-calculable check for any numerics
- [ ] `ruff check src tests` clean
- [ ] Docstring states units + array shapes for new public functions
- [ ] Behaviour verified at runtime (run the example/script, not just unit tests)
- [ ] Docs/spec updated if behaviour or interface changed
- [ ] No edits outside your module without telling the owner
