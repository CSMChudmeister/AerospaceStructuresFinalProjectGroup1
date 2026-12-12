"""Add/edit dialogs for supports and loads. Owner: Shanko.  Spec: spec/SPEC-gui.md (S4)

Each dialog only turns its fields into a core condition (`condition(selection)`); it does no
numerics and does not touch the study. Values are typed in SI units (N, Pa, m, m/s^2) and
accept scientific notation such as 1e3.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fesolver.core.types import (
    FixedSupport,
    ForceLoad,
    GravityLoad,
    PressureLoad,
    Selection,
)
from fesolver.gui.conditions import type_label

AXES = "XYZ"
LOAD_TYPES = ("Force", "Pressure", "Gravity")


def parse_number(text: str, label: str) -> float:
    """float(text) or a ValueError naming the field and the text the user typed."""
    try:
        return float(text.strip())
    except ValueError:
        raise ValueError(f"{label}: {text!r} is not a number.") from None


def _num_edit(value: float, parent: QWidget) -> QLineEdit:
    edit = QLineEdit(f"{value:g}", parent)
    edit.setToolTip("A number in SI units, e.g. 1000 or 1e3")
    return edit


class _ConditionDialog(QDialog):
    """Name field, an optional 'apply to the current selection' box (editing only), OK/Cancel."""

    def __init__(self, parent: QWidget | None, title: str, name: str, editing: bool) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name_edit = QLineEdit(name, self)
        form.addRow("Name:", self.name_edit)
        self._lay.addLayout(form)
        self._body = QVBoxLayout()
        self._lay.addLayout(self._body)
        self.reselect_check = QCheckBox("Apply to the current selection", self)
        self.reselect_check.setToolTip("Unticked: keep the faces this condition already uses")
        self.reselect_check.setVisible(editing)
        self._lay.addWidget(self.reselect_check)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._lay.addWidget(buttons)

    @property
    def name(self) -> str:
        return self.name_edit.text().strip()


class SupportDialog(_ConditionDialog):
    """Fixed support / roller / prescribed displacement: tick the fixed axes, give values (m)."""

    def __init__(self, parent: QWidget | None, name: str,
                 support: FixedSupport | None = None) -> None:
        super().__init__(parent, "Edit support" if support else "Add support",
                         support.name if support else name, editing=support is not None)
        sup = support or FixedSupport(name, Selection())
        self._body.addWidget(QLabel("Fixed directions and prescribed displacement [m]\n"
                                    "(all ticked with 0 = fixed; untick for a roller)", self))
        grid = QFormLayout()
        self.fixed_checks: list[QCheckBox] = []
        self.value_edits: list[QLineEdit] = []
        for a in range(3):
            row = QHBoxLayout()
            check = QCheckBox("fixed", self)
            check.setChecked(sup.fixed[a])
            edit = _num_edit(sup.values[a], self)
            check.toggled.connect(edit.setEnabled)
            edit.setEnabled(sup.fixed[a])
            row.addWidget(check)
            row.addWidget(edit)
            grid.addRow(f"{AXES[a]}:", row)
            self.fixed_checks.append(check)
            self.value_edits.append(edit)
        self._body.addLayout(grid)

    def condition(self, selection: Selection) -> FixedSupport:
        fixed = tuple(c.isChecked() for c in self.fixed_checks)
        values = tuple(parse_number(e.text(), f"{AXES[a]} displacement") if fixed[a] else 0.0
                       for a, e in enumerate(self.value_edits))
        return FixedSupport(self.name, selection, fixed, values)


class LoadDialog(_ConditionDialog):
    """Force (N, total over the faces), pressure (Pa, + pushes in) or gravity (m/s^2)."""

    def __init__(self, parent: QWidget | None, name_for: Callable[[str], str],
                 load=None) -> None:
        start = type_label(load) if load is not None else LOAD_TYPES[0]
        super().__init__(parent, "Edit load" if load else "Add load",
                         load.name if load else name_for(start), editing=load is not None)
        self._name_for = name_for
        self._auto_name = load is None          # follow the type until the user types a name
        self.name_edit.textEdited.connect(lambda _t: setattr(self, "_auto_name", False))

        form = QFormLayout()
        self.type_combo = QComboBox(self)
        self.type_combo.addItems(LOAD_TYPES)
        self.type_combo.setEnabled(load is None)    # editing keeps the type
        form.addRow("Type:", self.type_combo)
        self._body.addLayout(form)

        self.pages = QStackedWidget(self)
        force = load.force if isinstance(load, ForceLoad) else (0.0, 0.0, 0.0)
        self.force_edits = self._vector_page("Total force [N] (global axes)", force)
        p = load.pressure if isinstance(load, PressureLoad) else 0.0
        page = QWidget(self)
        pf = QFormLayout(page)
        self.pressure_edit = _num_edit(p, page)
        self.pressure_edit.setToolTip("Pa, normal to the faces; positive pushes INTO the body")
        pf.addRow("Pressure [Pa]:", self.pressure_edit)
        self.pages.addWidget(page)
        g = load.acceleration if isinstance(load, GravityLoad) else GravityLoad().acceleration
        self.gravity_edits = self._vector_page("Acceleration [m/s^2] (whole body)", g)
        self._body.addWidget(self.pages)

        self.type_combo.currentTextChanged.connect(self._on_type)
        self.type_combo.setCurrentText(start)
        self._on_type(start)

    def _vector_page(self, title: str, value) -> list[QLineEdit]:
        page = QWidget(self)
        form = QFormLayout(page)
        form.addRow(QLabel(title, page))
        edits = []
        for a in range(3):
            e = _num_edit(value[a], page)
            form.addRow(f"{AXES[a]}:", e)
            edits.append(e)
        self.pages.addWidget(page)
        return edits

    def _on_type(self, text: str) -> None:
        self.pages.setCurrentIndex(LOAD_TYPES.index(text))
        if self._auto_name:
            self.name_edit.setText(self._name_for(text))
        self.reselect_check.setEnabled(text != "Gravity")

    def condition(self, selection: Selection):
        kind = self.type_combo.currentText()
        if kind == "Force":
            f = tuple(parse_number(e.text(), f"F{AXES[a].lower()}")
                      for a, e in enumerate(self.force_edits))
            return ForceLoad(self.name, selection, f)
        if kind == "Pressure":
            return PressureLoad(self.name, selection,
                                parse_number(self.pressure_edit.text(), "Pressure"))
        g = tuple(parse_number(e.text(), f"g{AXES[a].lower()}")
                  for a, e in enumerate(self.gravity_edits))
        return GravityLoad(self.name, g)
