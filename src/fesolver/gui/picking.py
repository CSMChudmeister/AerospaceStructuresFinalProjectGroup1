"""Which faces the user has clicked. Owner: Shanko.  Spec: spec/SPEC-gui.md (S3)

No Qt and no VTK here, so the click rules are testable in CI. The window turns a mouse click
into a surface-triangle id (`fesolver.viz.pick_tri`) and hands it to `FaceSelection.pick`.

A "face" is a CAD-like group of triangles from `Mesh.surface_groups`. When a mesh has no
groups, every triangle is its own face.
"""
from __future__ import annotations

import numpy as np

from fesolver.core.types import IntArray, Mesh, Selection


class FaceSelection:
    """The picked faces of one mesh. Click rules (SolidWorks-like):

    - click a face: select only that face;
    - shift-click a face: add it, or remove it if already selected;
    - click empty space: clear (shift-click empty space does nothing).
    """

    def __init__(self, mesh: Mesh) -> None:
        self.mesh = mesh
        k = len(mesh.surface_tris)
        groups = mesh.surface_groups
        self._groups = np.arange(k) if groups is None else np.asarray(groups)
        self.faces: list[int] = []          # in pick order

    @property
    def is_empty(self) -> bool:
        return not self.faces

    def face_of(self, tri_id: int) -> int:
        k = len(self._groups)
        if not 0 <= tri_id < k:
            raise IndexError(f"surface triangle {tri_id} out of range (mesh has {k})")
        return int(self._groups[tri_id])

    def pick(self, tri_id: int | None, additive: bool = False) -> None:
        """Apply one click on surface triangle `tri_id` (None = clicked on nothing)."""
        if tri_id is None:
            if not additive:
                self.clear()
            return
        face = self.face_of(int(tri_id))
        if not additive:
            self.faces = [face]
        elif face in self.faces:
            self.faces.remove(face)
        else:
            self.faces.append(face)

    def clear(self) -> None:
        self.faces = []

    @property
    def tri_ids(self) -> IntArray:
        """Sorted indices into `mesh.surface_tris` of every triangle on the selected faces."""
        if not self.faces:
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(np.isin(self._groups, self.faces)).astype(np.int64)

    def to_selection(self) -> Selection:
        return Selection(tri_ids=self.tri_ids)

    def summary(self) -> str:
        n = len(self.faces)
        if n == 0:
            return "Nothing selected"
        return f"{n} face{'s' if n != 1 else ''} ({len(self.tri_ids)} triangles)"
