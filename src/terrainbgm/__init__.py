"""terrainbgm: terrain-following O-grid background mesh generator.

Pure-Python generator that emits OpenFOAM constant/polyMesh directly
(SPEC.md). Milestone M1: config + O-grid lattice + flat-terrain direct
polyMesh emission + trilinear Jacobian quality gate.
"""

__version__ = "0.1.0"

from .config import Config, ConfigError, QualityConfig, TerrainConfig, load_config
from .adapt import AdaptError, AdaptReport, solve_adaptive
from .columns import build_mesh
from .lattice import LatticeError, MeshData, PlanLattice, build_plan_lattice
from .surfaces import SurfaceLadder, build_ladder, check_monotonicity
from .terrain import TerrainError, TerrainField, sample_terrain

__all__ = [
    "Config",
    "ConfigError",
    "QualityConfig",
    "TerrainConfig",
    "load_config",
    "AdaptError",
    "AdaptReport",
    "solve_adaptive",
    "LatticeError",
    "MeshData",
    "PlanLattice",
    "build_plan_lattice",
    "build_mesh",
    "SurfaceLadder",
    "build_ladder",
    "check_monotonicity",
    "TerrainError",
    "TerrainField",
    "sample_terrain",
    "__version__",
]
