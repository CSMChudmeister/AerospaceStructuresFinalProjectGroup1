"""Qt main window. Owner: Shanko.  Spec: spec/SPEC-gui.md

Rule: the GUI never does numerics. It builds a `Study`, calls `fesolver.pipeline.run_study`
(in a worker thread), and hands the `Results` to `fesolver.viz.show_results`.
"""
from __future__ import annotations


def main() -> None:
    raise NotImplementedError("owner: Shanko")


if __name__ == "__main__":
    main()
