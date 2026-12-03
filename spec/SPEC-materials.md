# SPEC materials — owner Kaden — depends on: core
Goal: pick from a large verified list; allow custom entry.
- `materials.json` >= 40 aerospace/structural materials (Al, Ti, steels, Mg, Ni alloys, copper, brass, plus plastics) each with `source`.
- `list_materials(category)`, `get_material(name)`; add `custom_material(...)` and save/load user materials to `~/.fesolver/materials.json`.
Data rules: only isotropic linear-elastic rows (E, nu, rho, yield, UTS). Source from MIL-HDBK-5J / MMPDS / supplier datasheets. Do NOT bulk-scrape MatWeb (terms of use). Seed rows currently say "TODO verify".
Acceptance: every row passes `Material` validation; test fails if `source` is empty/TODO; E sanity range per category.
