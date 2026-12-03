# SPEC gui — owner Shanko — depends on: core, viz (+ mesh_io/materials/conditions/pipeline as they land)
Goal: the whole workflow without code.
Layout: left tree/panels (Model -> Material -> Supports -> Loads -> Run -> Results), centre `pyvistaqt.QtInteractor`.
Features, in order: open mesh (+ optional STL overlay, unit dropdown mm/m/in) -> material combo + custom dialog -> click-to-pick face (uses `surface_groups`, shift for multi) -> add support / force / pressure / gravity with editable values and delete -> Run in `QThread` with error dialog -> results dropdown (`Results.scalar_fields()`), deformation-scale slider, legend range, probe value.
Rule: no numerics in the GUI. Output of the setup is a `Study`; calls `pipeline.run_study`.
Mock-first: until others land, wrap loaders/pipeline in an interface and use `make_box_mesh` / `make_fake_results`.
Acceptance: manual script in tasks/todo.md (S-checklist) passes; `pytest -m gui` smoke test constructs the window offscreen.
