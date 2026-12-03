"""THE CONTRACT between modules.  Changing this file needs sign-off from all four people.

Conventions (never violate; every module relies on them):
  * Units are SI internally: metres, pascals, newtons, kilograms.  Importers convert.
  * Indices are 0-based.  DOF index of node n, axis a (0=x,1=y,2=z) is 3*n + a.
  * Voigt order for stress/strain: [xx, yy, zz, xy, yz, zx].  Strain uses ENGINEERING shear
    (gamma = 2*epsilon_shear), so stress = D @ strain with D from `constitutive_matrix`.
  * Linear tetrahedra (tet4) with positive volume. Node order (n0,n1,n2,n3), right-handed.
  * Surface triangles are outward-oriented.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_EMPTY_INT = np.empty(0, dtype=np.int64)


# ----------------------------------------------------------------------------- helpers
def dofs_of(node_ids: IntArray) -> IntArray:
    """Global DOF indices (3 per node, x/y/z interleaved) for the given nodes."""
    node_ids = np.asarray(node_ids, dtype=np.int64)
    return (3 * node_ids[:, None] + np.arange(3)).ravel()


def constitutive_matrix(youngs_modulus: float, poissons_ratio: float) -> FloatArray:
    """6x6 isotropic linear-elastic D matrix (3D, Voigt, engineering shear strain)."""
    e, nu = youngs_modulus, poissons_ratio
    c = e / ((1 + nu) * (1 - 2 * nu))
    d = np.zeros((6, 6))
    d[:3, :3] = nu
    d[np.arange(3), np.arange(3)] = 1 - nu
    d[np.arange(3, 6), np.arange(3, 6)] = (1 - 2 * nu) / 2
    return c * d


# ----------------------------------------------------------------------------- geometry
@dataclass(frozen=True, eq=False)
class Mesh:
    """Volume mesh of linear tets.  Build with `Mesh.from_tets` unless you know better."""

    nodes: FloatArray                         # (N, 3) metres
    elements: IntArray                        # (M, 4) node indices
    surface_tris: IntArray                    # (K, 3) outward boundary triangles
    surface_groups: IntArray | None = None    # (K,) CAD-like "face id" per triangle (for picking)
    element_type: Literal["tet4"] = "tet4"    # tet10 is a stretch goal -> would extend this

    def __post_init__(self) -> None:
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError(f"nodes must be (N,3), got {self.nodes.shape}")
        if self.elements.ndim != 2 or self.elements.shape[1] != 4:
            raise ValueError(f"elements must be (M,4) tet4, got {self.elements.shape}")
        if self.surface_tris.ndim != 2 or self.surface_tris.shape[1] != 3:
            raise ValueError(f"surface_tris must be (K,3), got {self.surface_tris.shape}")
        if not np.issubdtype(self.elements.dtype, np.integer):
            raise ValueError("elements must be an integer array")
        if self.elements.size and (self.elements.min() < 0 or self.elements.max() >= len(self.nodes)):
            raise ValueError("elements reference nodes out of range")
        if self.surface_groups is not None and self.surface_groups.shape != (len(self.surface_tris),):
            raise ValueError("surface_groups must have one entry per surface triangle")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @classmethod
    def from_tets(cls, nodes: FloatArray, elements: IntArray,
                  surface_groups: IntArray | None = None) -> Mesh:
        """Fix tet orientation, extract the boundary surface, validate."""
        from fesolver.core.mesh_utils import extract_surface_tris, fix_orientation

        nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        elements = np.asarray(elements, dtype=np.int64)
        if elements.size and (elements.min() < 0 or elements.max() >= len(nodes)):
            raise ValueError("elements reference nodes out of range")
        elements = fix_orientation(nodes, elements)
        return cls(nodes, elements, extract_surface_tris(elements), surface_groups)


# ----------------------------------------------------------------------------- material
@dataclass(frozen=True)
class Material:
    """Linear isotropic elastic material, SI units."""

    name: str
    youngs_modulus: float                 # Pa
    poissons_ratio: float                 # -
    density: float                        # kg/m^3
    yield_strength: float | None = None   # Pa (used for safety factor)
    ultimate_strength: float | None = None
    category: str = ""                    # e.g. "Aluminum", "Steel", "Titanium"
    source: str = ""                      # where the numbers came from

    def __post_init__(self) -> None:
        if self.youngs_modulus <= 0:
            raise ValueError("youngs_modulus must be > 0")
        if not -1.0 < self.poissons_ratio < 0.5:
            raise ValueError("poissons_ratio must be in (-1, 0.5)")
        if self.density <= 0:
            raise ValueError("density must be > 0")

    @property
    def D(self) -> FloatArray:
        return constitutive_matrix(self.youngs_modulus, self.poissons_ratio)


# ----------------------------------------------------------------------------- user inputs
@dataclass(frozen=True)
class Selection:
    """What the user picked.  `tri_ids` index Mesh.surface_tris; nodes = all nodes on those tris.
    `node_ids` is for point loads/supports.  Use one or both."""

    tri_ids: IntArray = field(default_factory=lambda: _EMPTY_INT)
    node_ids: IntArray = field(default_factory=lambda: _EMPTY_INT)


@dataclass(frozen=True)
class FixedSupport:
    """Prescribed displacement. Default = fully fixed (encastre). Set fixed=(False,..) for rollers."""

    name: str
    selection: Selection
    fixed: tuple[bool, bool, bool] = (True, True, True)
    values: tuple[float, float, float] = (0.0, 0.0, 0.0)   # m


@dataclass(frozen=True)
class ForceLoad:
    """Total force (N, global axes) spread uniformly over the selected face(s)/node(s)."""

    name: str
    selection: Selection
    force: tuple[float, float, float]


@dataclass(frozen=True)
class PressureLoad:
    """Pressure (Pa) normal to selected faces. Positive = pushing INTO the body."""

    name: str
    selection: Selection
    pressure: float


@dataclass(frozen=True)
class GravityLoad:
    """Body force from self-weight: rho * g over all elements. Acceleration in m/s^2."""

    name: str = "gravity"
    acceleration: tuple[float, float, float] = (0.0, 0.0, -9.81)


Load = ForceLoad | PressureLoad | GravityLoad


@dataclass(frozen=True)
class Study:
    """Everything the user sets up in the GUI. This is the GUI's output and the pipeline's input."""

    mesh: Mesh
    material: Material
    supports: list[FixedSupport] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)


# ----------------------------------------------------------------------------- stage outputs
@dataclass(frozen=True, eq=False)
class BoundaryConditions:
    """`conditions` output / `solver` input: everything resolved to DOF level."""

    fixed_dofs: IntArray        # (F,) sorted unique global DOF indices
    fixed_values: FloatArray    # (F,) prescribed displacement for each fixed DOF (m)
    force: FloatArray           # (3N,) consistent nodal force vector (N)


@dataclass(frozen=True, eq=False)
class Solution:
    """`solver` output / `post` input."""

    displacement: FloatArray    # (N, 3) m
    reactions: FloatArray       # (N, 3) N (zero at free DOFs)


@dataclass(frozen=True, eq=False)
class Results:
    """`post` output / `viz` + `gui` input. Nodal arrays are what gets plotted."""

    displacement: FloatArray          # (N, 3) m
    reactions: FloatArray             # (N, 3) N
    strain_elem: FloatArray           # (M, 6) engineering Voigt
    stress_elem: FloatArray           # (M, 6) Pa
    stress_nodal: FloatArray          # (N, 6) Pa, volume-weighted average of adjacent elements
    strain_nodal: FloatArray          # (N, 6)
    von_mises_nodal: FloatArray       # (N,) Pa
    von_mises_elem: FloatArray        # (M,) Pa
    extra_nodal_scalars: dict[str, FloatArray] = field(default_factory=dict)  # e.g. safety factor

    def scalar_fields(self) -> dict[str, FloatArray]:
        """{display label: (N,) array}. The GUI's result dropdown is built from this."""
        fields = {
            "Von Mises stress [Pa]": self.von_mises_nodal,
            "Displacement magnitude [m]": np.linalg.norm(self.displacement, axis=1),
            "Displacement X [m]": self.displacement[:, 0],
            "Displacement Y [m]": self.displacement[:, 1],
            "Displacement Z [m]": self.displacement[:, 2],
        }
        fields.update(self.extra_nodal_scalars)
        return fields
