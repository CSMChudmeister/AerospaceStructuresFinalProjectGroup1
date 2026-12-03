# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv            # if 3.12 is missing, use: py -3.11 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,gui]"
pytest -q -m "not gui"
Write-Host "`nSetup OK. Activate later with: .\.venv\Scripts\Activate.ps1"
Write-Host "Optional meshing tools: pip install -e `".[meshing]`"  (gmsh, pytetwild)"
