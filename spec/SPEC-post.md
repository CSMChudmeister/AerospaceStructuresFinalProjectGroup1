# SPEC post — owner Brian — depends on: core
Goal: stress/strain fields ready to plot.
- Per element: eps = B u_e (implement B locally so post does not depend on solver internals; cross-check against Xander in the integration test), sigma = D eps.
- Von Mises from Voigt stress; principal stresses; nodal values = volume-weighted average of adjacent elements.
- `Safety factor (yield)` = yield / von Mises nodal when material has a yield strength (cap display at e.g. 15).
Acceptance: uniform-strain field gives exact stress; von Mises of uniaxial stress equals |sigma|; pure shear tau -> sqrt(3)*tau; works on `make_box_mesh` with a hand-built `Solution` (no solver needed).
