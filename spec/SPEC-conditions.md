# SPEC conditions — owner Brian — depends on: core
Goal: turn user intent into DOF-level BCs.
- `select_tris_on_plane/in_box/by_group` return `Selection`s (GUI picking uses the same type).
- `build_boundary_conditions(study)`: supports -> `fixed_dofs`,`fixed_values` (sorted unique; overlapping supports merge, conflicting values warn); `ForceLoad` spread by area (or evenly on nodes if node_ids), `PressureLoad` = p*A*(-outward normal)/3 per tri node, `GravityLoad` = rho*g*V/4 per tet node.
Acceptance (unit tests): total applied force equals requested to 1e-9 relative; pressure on a closed-box face = p*A; gravity total = rho*V*g; roller (partial fixed) fixes only chosen DOFs.
