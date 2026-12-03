# AGENTS.md — rules for AI coding agents (and humans) working in this repo

Read first: `spec/SPEC.md`, `spec/capability-map.md`, the SPEC for YOUR module, `src/fesolver/core/types.py`.

## Skills (addyosmani/agent-skills — install with `scripts/install_skills.ps1 -Role <you>`)
Follow `using-agent-skills`: surface assumptions, stop on confusion, keep scope tight, verify with evidence.
Flow per task: spec -> `planning-and-task-breakdown` -> `test-driven-development` -> `incremental-implementation`
-> `code-review-and-quality` -> `git-workflow-and-versioning`. Use `doubt-driven-development` on numerics.

## Hard rules
1. Touch only your module (see CODEOWNERS). Cross-module need? Open an issue; don't edit.
2. `core/types.py` is frozen. Never edit it without a `contract-change` issue and 4 approvals.
3. SI units, 0-based indices, DOF = 3*node + axis, Voigt [xx,yy,zz,xy,yz,zx] with engineering shear, tet4 positive volume.
4. Write a failing test first; numerics need an analytical/hand-calc check with a stated tolerance.
5. Vectorise with numpy; no Python loops over elements in hot paths.
6. The GUI contains no numerics; it builds a `Study` and calls `pipeline.run_study`.
7. Before pushing: `pytest -q -m "not gui"` and `ruff check src tests`.
8. Use `fesolver.testing.make_box_mesh` / `make_fake_results` instead of waiting for other modules.
