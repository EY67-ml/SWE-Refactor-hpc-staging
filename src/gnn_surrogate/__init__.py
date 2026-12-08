
"""GNN surrogate modelling for coastal shallow-water simulations."""

from pathlib import Path

# Also discover modules in the project-level scripts directory.
_scripts_dir = Path(__file__).resolve().parents[2] / "scripts"

if _scripts_dir.is_dir():
    __path__.append(str(_scripts_dir.parent))
