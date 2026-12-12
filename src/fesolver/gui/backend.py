"""What the GUI calls to load meshes, look up materials and run a study. Owner: Shanko.

The window only talks to a `Backend`, so it can run mock-first (spec/SPEC-gui.md) while other
modules are unfinished: `MockBackend` uses the shared test fixtures, `RealBackend` wraps
mesh_io / materials / pipeline. No Qt in this file, so it is testable in CI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from fesolver.core.types import Material, Mesh, Results, Study

# Length unit of the mesh FILE -> factor that converts it to metres (SI internally).
# First entry is the GUI default (Gmsh/CAD exports are usually in mm).
UNIT_SCALES: dict[str, float] = {"mm": 1e-3, "m": 1.0, "in": 0.0254}


class Backend(Protocol):
    def load_mesh(self, path: str | Path, unit_scale: float) -> Mesh: ...
    def list_materials(self) -> list[str]: ...
    def get_material(self, name: str) -> Material: ...
    def run_study(self, study: Study) -> Results: ...


class RealBackend:
    """The real modules. `run_study` raises until conditions/solver/post have landed."""

    def load_mesh(self, path: str | Path, unit_scale: float) -> Mesh:
        from fesolver.mesh_io import load_mesh

        return load_mesh(path, unit_scale=unit_scale)

    def list_materials(self) -> list[str]:
        from fesolver.materials import list_materials

        return list_materials()

    def get_material(self, name: str) -> Material:
        from fesolver.materials import get_material

        return get_material(name)

    def run_study(self, study: Study) -> Results:
        from fesolver.pipeline import run_study

        return run_study(study)


class MockBackend(RealBackend):
    """Ignores the file and returns the fixture box mesh; results are `make_fake_results`.

    Materials still come from the real library (it is plain data and already merged).
    """

    def load_mesh(self, path: str | Path, unit_scale: float) -> Mesh:
        from fesolver.mesh_io import segment_surface
        from fesolver.testing import make_box_mesh

        box = make_box_mesh()
        nodes = box.nodes * unit_scale          # pretend the file was in the chosen unit
        groups = segment_surface(nodes, box.surface_tris)
        return Mesh(np.ascontiguousarray(nodes), box.elements, box.surface_tris, groups)

    def run_study(self, study: Study) -> Results:
        from fesolver.testing import make_fake_results

        return make_fake_results(study.mesh)
