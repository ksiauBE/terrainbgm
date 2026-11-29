"""Configuration dataclasses, YAML/JSON loading and validation (SPEC.md 3).

All parameters live in frozen dataclasses; loading validates ranges and the
conformality constraints of SPEC 4.3 (core edge subdivision vs. sectors,
ring growth, z-ladder expansion).  Pure functions only: no global state.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised for any invalid config / terrain input (CLI exit code 2)."""


@dataclass(frozen=True)
class TerrainConfig:
    """Terrain input.  M1/M2: 'flat' (constant z) or 'stl' (ray-cast sampling,
    SPEC 4.2).  `stl` is resolved to an absolute path at load time."""

    mode: str = "flat"
    z: float = 0.0
    stl: str | None = None


@dataclass(frozen=True)
class QualityConfig:
    """Quality thresholds (SPEC 3, 5).  det_min must be > 0.

    aspect_max applies to near-ground cells only (max/min edge length); the
    default 200 catches sliver cells but not legitimate flat far-field
    near-ground layers (e.g. 100 m x 2 m at the outer rings).
    """

    det_min: float = 1e-12
    det_ratio_max: float = 10.0
    nonortho_proxy_max: float = 65.0  # degrees, stricter than SHM (SPEC 11)
    aspect_max: float = 200.0


@dataclass(frozen=True)
class SmoothingConfig:
    """Optional post-generation Laplacian smoothing of the interior z
    interfaces (smooth.py).  Disabled by default; boundaries (ground, lid,
    outer ring) are never moved."""

    enabled: bool = False
    iterations: int = 5
    omega: float = 0.6  # under-relaxation factor in (0, 1]


@dataclass(frozen=True)
class MeshTuningConfig:
    """Optional mesh-shape tuning (all default to current behavior).

    plan_smooth: Laplacian passes on interior plan nodes (smoother
        core->annulus transition; outer boundary nodes never move; terrain
        is re-sampled at the moved nodes).  The mesh stays fully hexahedral,
        just no longer structured.
    plan_omega: under-relaxation for the plan smoothing.
    slope_lift: extra interface offset in steep terrain,
        h_k(n) = z_ladder[k-1] * (1 + slope_lift * slope(n)) for k >= 2
        (level 1 / first layer keeps its nominal thickness).  Pushes the
        upper layers up in Z where the slope squeezes them.
    normal_blend: 0 = straight-z columns; 1 = columns follow the ground
        surface normal at ground level, blending back to vertical at the
        lid.  Node xy offset at level k: -blend*(1-h/H)*h*grad(z_ground).
    """

    plan_smooth: int = 0
    plan_omega: float = 0.6
    slope_lift: float = 0.0
    normal_blend: float = 0.0
    street_snap: float = 0.0  # capture radius (m): core nodes within this distance of a
                              # street in streets_file are snapped onto it (seed strips),
                              # then laplacian-expanded to the fixed boundary; 0 = off


@dataclass(frozen=True)
class Config:
    center: tuple[float, float]
    core_half: float
    core_nx: int
    core_ny: int
    core_grade_x: float
    core_grade_y: float
    n_sectors: int
    n_azim: int
    rings: tuple[float, ...]
    n_radial_k: tuple[int, ...]
    z_ladder: tuple[float, ...]
    z_top: float
    sigma_growth: float
    terrain: TerrainConfig = TerrainConfig()
    quality: QualityConfig = QualityConfig()
    smoothing: SmoothingConfig = SmoothingConfig()
    mesh: MeshTuningConfig = MeshTuningConfig()
    core_angle_deg: float = 0.0  # core square rotation (street alignment)
    streets_file: str | None = None  # optional street polylines (see streets.py)

    # ---- derived quantities -------------------------------------------------
    @property
    def n_rings(self) -> int:
        return len(self.rings)

    @property
    def n_z(self) -> int:
        """Number of vertical blocks per column."""
        return len(self.z_ladder) + 1

    @property
    def sector_angle_deg(self) -> float:
        return 360.0 / self.n_sectors

    @property
    def outer_radius(self) -> float:
        return self.rings[-1]

    @property
    def z_interfaces(self) -> tuple[float, ...]:
        """Nominal (flat-terrain) interface heights B_0..B_K.  For STL terrain
        the per-node interfaces are z_ground(x,y) + z_ladder (columns.py)."""
        base = self.terrain.z
        return (base,) + tuple(base + h for h in self.z_ladder) + (self.z_top,)

    @property
    def z_thicknesses(self) -> tuple[float, ...]:
        b = self.z_interfaces
        return tuple(b[k + 1] - b[k] for k in range(len(b) - 1))

    @property
    def n_rays(self) -> int:
        """Total azimuthal rays around the full circle (sectors x n_azim)."""
        return self.n_sectors * self.n_azim


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    "core_grade_x": 1.2,
    "core_grade_y": 1.2,
    "n_sectors": 24,
    "sigma_growth": 2.0,
    "terrain": {"mode": "flat", "z": 0.0},
    "quality": {},
    "smoothing": {},
    "mesh": {},
    "core_angle_deg": 0.0,
    "streets_file": None,
}


def _as_float_list(v: Any, name: str) -> tuple[float, ...]:
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ConfigError(f"'{name}' must be a non-empty list of numbers")
    out = []
    for x in v:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            raise ConfigError(f"'{name}' entries must be numbers, got {x!r}")
        out.append(float(x))
    return tuple(out)


def _as_int_list(v: Any, name: str) -> tuple[int, ...]:
    if not isinstance(v, (list, tuple)) or len(v) == 0:
        raise ConfigError(f"'{name}' must be a non-empty list of integers")
    out = []
    for x in v:
        if not isinstance(x, int) or isinstance(x, bool):
            raise ConfigError(f"'{name}' entries must be integers, got {x!r}")
        out.append(int(x))
    return tuple(out)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML (or JSON, by suffix) config file."""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    text = p.read_text()
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping, got {type(data).__name__}")
    # resolve a relative STL path up-front so config_from_dict can inspect the
    # terrain z-range (needed for z.layers: "lid")
    td = data.get("terrain")
    if isinstance(td, dict) and td.get("mode") == "stl" and td.get("stl"):
        sp = Path(str(td["stl"]))
        if not sp.is_absolute():
            sp = (p.parent / sp).resolve()
        if not sp.exists():
            raise ConfigError(f"terrain STL not found: {sp}")
        data = dict(data)
        data["terrain"] = dict(td, stl=str(sp))
    # resolve streets_file and derive core_angle_deg from it unless given
    sf = data.get("streets_file")
    if sf:
        sp = Path(str(sf))
        if not sp.is_absolute():
            sp = (p.parent / sp).resolve()
        if not sp.exists():
            raise ConfigError(f"streets file not found: {sp}")
        data = dict(data)
        data["streets_file"] = str(sp)
        if "core_angle_deg" not in data:
            from .streets import StreetsError, streets_angle_from_file

            try:
                data["core_angle_deg"] = streets_angle_from_file(sp)
            except StreetsError as e:
                raise ConfigError(str(e)) from e
    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> Config:
    d = dict(data)
    for k, v in _DEFAULTS.items():
        d.setdefault(k, v)

    # ---- center / core ------------------------------------------------------
    center_raw = d.get("center")
    if (
        not isinstance(center_raw, (list, tuple))
        or len(center_raw) != 2
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in center_raw)
    ):
        raise ConfigError("'center' must be a list of two numbers [x, y]")
    center = (float(center_raw[0]), float(center_raw[1]))

    core_half = d.get("core_half")
    if not isinstance(core_half, (int, float)) or isinstance(core_half, bool) or core_half <= 0:
        raise ConfigError("'core_half' must be a positive number")
    core_half = float(core_half)

    n_sectors = d.get("n_sectors")
    if not isinstance(n_sectors, int) or isinstance(n_sectors, bool):
        raise ConfigError("'n_sectors' must be an integer")
    if n_sectors % 12 != 0 or n_sectors < 24:
        raise ConfigError(
            f"'n_sectors' must be a multiple of 12 with 360/n_sectors <= 15 deg, "
            f"i.e. n_sectors >= 24; got {n_sectors}"
        )

    n_azim = d.get("n_azim")
    if not isinstance(n_azim, int) or isinstance(n_azim, bool) or n_azim < 1:
        raise ConfigError("'n_azim' must be a positive integer")

    # Conformality (SPEC 4.3): the core square edge subdivision must equal the
    # azimuthal cells of the sectors spanning that edge.  With uniform sector
    # angles, each core edge is spanned by n_sectors/4 sectors, each with
    # n_azim cells, so core_nx == core_ny == n_azim * n_sectors/4.  If the user
    # omits core_nx/core_ny they are derived; if given they must match.
    derived = n_azim * (n_sectors // 4)
    core_nx = d.get("core_nx")
    core_ny = d.get("core_ny")
    if core_nx is None:
        core_nx = derived
    if core_ny is None:
        core_ny = derived
    if not isinstance(core_nx, int) or isinstance(core_nx, bool) or core_nx < 1:
        raise ConfigError("'core_nx' must be a positive integer")
    if not isinstance(core_ny, int) or isinstance(core_ny, bool) or core_ny < 1:
        raise ConfigError("'core_ny' must be a positive integer")
    if core_nx != derived or core_ny != derived:
        raise ConfigError(
            "conformality violation (SPEC 4.3): core_nx and core_ny must both equal "
            f"n_azim * n_sectors/4 = {derived} (got core_nx={core_nx}, core_ny={core_ny}); "
            "the core edge subdivision must match the azimuthal cells of the sectors "
            "spanning that edge"
        )

    core_grade_x = float(d.get("core_grade_x"))
    core_grade_y = float(d.get("core_grade_y"))
    for name, g in (("core_grade_x", core_grade_x), ("core_grade_y", core_grade_y)):
        if not (1.0 < g <= 1.2 + 1e-12):
            raise ConfigError(f"'{name}' must be in (1.0, 1.2], got {g}")

    # Uniform-angle O-grid realized grading bound: adjacent core edge cells
    # differ by at most 1 + sin(2*delta) with delta = 360/(n_sectors*n_azim).
    delta_deg = 360.0 / (n_sectors * n_azim)
    realized = 1.0 + math.sin(math.radians(2.0 * delta_deg))
    if realized > min(core_grade_x, core_grade_y) + 1e-12:
        raise ConfigError(
            f"core grading bound violated: with n_sectors={n_sectors}, n_azim={n_azim} the "
            f"uniform-angle core edge grading reaches {realized:.4f} > core_grade "
            f"({min(core_grade_x, core_grade_y)}); increase n_sectors*n_azim to >= 72 "
            "or relax core_grade_x/y"
        )

    # ---- rings / radial -----------------------------------------------------
    # Legacy form: explicit `rings` + `n_radial_k`.  Simple form: `radius` +
    # `annulus: {r1, growth, radial}` — rings and per-ring cell counts are
    # then derived automatically (ratio <= growth by construction).
    annulus = d.get("annulus") or {}
    if not isinstance(annulus, dict):
        raise ConfigError("'annulus' must be a mapping")
    has_rings, has_radius = "rings" in d, "radius" in d
    if has_rings == has_radius:  # both or neither
        raise ConfigError(
            "specify the outer boundary either as 'rings' (legacy) or as "
            "'radius' (+ optional 'annulus'), not both/neither"
        )
    if "rings" in d and "radial" in annulus:
        raise ConfigError("use either 'n_radial_k' or 'annulus.radial', not both")

    if "rings" in d:
        rings = _as_float_list(d["rings"], "rings")
        n_radial_k = _as_int_list(d["n_radial_k"], "n_radial_k")
    else:
        radius = d.get("radius")
        if not isinstance(radius, (int, float)) or isinstance(radius, bool) or radius <= 0:
            raise ConfigError("'radius' must be a positive number (outer ring radius)")
        radius = float(radius)
        growth = float(annulus.get("growth", 1.25))
        if not (1.0 < growth <= 1.25 + 1e-12):
            raise ConfigError(f"annulus.growth must be in (1.0, 1.25], got {growth}")
        r1 = annulus.get("r1")
        if r1 is None:
            # default: smallest multiple of 5 m clearing the core square corner
            r1 = math.ceil(math.sqrt(2.0) * core_half * 1.02 / 5.0) * 5.0
        r1 = float(r1)
        if r1 <= 0 or r1 >= radius:
            raise ConfigError(f"annulus.r1 must be in (0, radius={radius}), got {r1}")
        rings_l = [r1]
        while rings_l[-1] * growth < radius:
            rings_l.append(math.floor(rings_l[-1] * growth * 1e6) / 1e6)
        rings_l.append(radius)
        rings = tuple(rings_l)

        radial = annulus.get("radial", "auto")
        if isinstance(radial, str):
            if radial != "auto":
                raise ConfigError("annulus.radial must be 'auto', an int, or a list")
            # auto: aim for roughly square annulus cells — radial cell size
            # ~ azimuthal cell size at mid-ring, but never finer than the mean
            # core edge (ring 1's inner boundary is the core square)
            core_edge = 2.0 * core_half / core_nx
            n_rays = n_sectors * n_azim
            counts = []
            r_prev = core_half
            for rk in rings:
                target = max(core_edge, math.pi * (r_prev + rk) / n_rays)
                counts.append(max(1, int(round((rk - r_prev) / target))))
                r_prev = rk
            n_radial_k = tuple(counts)
        elif isinstance(radial, int) and not isinstance(radial, bool):
            if radial < 1:
                raise ConfigError("annulus.radial must be >= 1")
            n_radial_k = (radial,) * len(rings)
        else:
            n_radial_k = _as_int_list(radial, "annulus.radial")

    if any(r <= 0 for r in rings):
        raise ConfigError("'rings' radii must be positive")
    for k in range(len(rings) - 1):
        if rings[k + 1] <= rings[k]:
            raise ConfigError("'rings' must be strictly increasing")
        if rings[k + 1] / rings[k] > 1.25 + 1e-12:
            raise ConfigError(
                f"ring growth ratio r_{k + 2}/r_{k + 1} = {rings[k + 1] / rings[k]:.6f} > 1.25"
            )
    if rings[0] < math.sqrt(2.0) * core_half * (1.0 + 1e-9):
        raise ConfigError(
            f"rings[0] = {rings[0]} must be >= sqrt(2)*core_half = "
            f"{math.sqrt(2.0) * core_half:.6f} so the first ring arc clears the core square"
        )
    if len(n_radial_k) != len(rings):
        raise ConfigError(
            f"'n_radial_k' must have one entry per ring ({len(rings)}), got {len(n_radial_k)}"
        )
    if any(n < 1 for n in n_radial_k):
        raise ConfigError("'n_radial_k' entries must be >= 1")

    # ---- z ladder -----------------------------------------------------------
    # Legacy form: explicit `z_ladder` (cumulative interface heights) + `z_top`.
    # Simple form: `z: {first, growth, layers, top}` — thicknesses
    # first*growth^k (floored so the expansion ratio stays <= growth) and the
    # cumulative ladder are derived automatically.
    has_zl, has_z = "z_ladder" in d, "z" in d
    if has_zl == has_z:  # both or neither
        raise ConfigError(
            "specify the axial ladder either as 'z_ladder'+'z_top' (legacy) or "
            "as 'z: {first, growth, layers, top}', not both/neither"
        )
    if "z_ladder" in d:
        z_ladder = _as_float_list(d["z_ladder"], "z_ladder")
        z_top = d.get("z_top")
        if not isinstance(z_top, (int, float)) or isinstance(z_top, bool):
            raise ConfigError("'z_top' must be a number")
        z_top = float(z_top)
    else:
        zc = d["z"]
        if not isinstance(zc, dict):
            raise ConfigError("'z' must be a mapping")
        first = float(zc.get("first", 2.0))
        growth = float(zc.get("growth", 1.2))
        layers_raw = zc.get("layers", 8)
        top = zc.get("top")
        if not isinstance(top, (int, float)) or isinstance(top, bool):
            raise ConfigError("z.top must be a number (lid height above sea level)")
        z_top = float(top)
        if not (1.0 < growth <= 1.2 + 1e-12):
            raise ConfigError(f"z.growth must be in (1.0, 1.2], got {growth}")
        if isinstance(layers_raw, str):
            if layers_raw not in ("lid", "top", "auto"):
                raise ConfigError(
                    "z.layers must be a positive int or 'lid' (auto-fill up to z.top), "
                    f"got {layers_raw!r}"
                )
            # resolve terrain z max: flat mode uses terrain.z; stl reads the STL bounds
            tmode = (d.get("terrain") or {}).get("mode", "flat")
            if tmode == "stl":
                from .terrain import load_stl_triangles

                stl = (d.get("terrain") or {}).get("stl")
                if not stl:
                    raise ConfigError("terrain.mode 'stl' requires terrain.stl <path>")
                tri = load_stl_triangles(stl)
                z_ref = float(tri[:, :, 2].max())
            else:
                z_ref = float((d.get("terrain") or {}).get("z", 0.0))
            # largest n with cumsum(first, growth, n) <= top - z_ref - first
            # (reserve one first-layer of clearance so the lid block stays valid)
            budget = z_top - z_ref - first
            if budget < first:
                raise ConfigError(
                    f"z.top ({z_top}) too low for terrain z max {z_ref}: no layer fits"
                )
            cum = 0.0
            t = first
            layers = 0
            while cum + t <= budget + 1e-12:
                cum += t
                layers += 1
                t = math.floor(t * growth * 1e6) / 1e6
            if layers < 1:
                raise ConfigError(
                    f"z.top ({z_top}) leaves no room for a first layer of {first} m "
                    f"above terrain z max {z_ref}"
                )
        else:
            layers = int(layers_raw)
            if layers < 1:
                raise ConfigError("z.layers must be >= 1")
        th = []
        t = first
        for _ in range(layers):
            th.append(t)
            t = math.floor(t * growth * 1e6) / 1e6  # keep t_{k+1}/t_k <= growth
        c = 0.0
        z_ladder_l = []
        for x in th:
            c += x
            z_ladder_l.append(c)
        z_ladder = tuple(z_ladder_l)

    if any(h <= 0 for h in z_ladder):
        raise ConfigError("'z_ladder' heights must be positive")
    for k in range(len(z_ladder) - 1):
        if z_ladder[k + 1] <= z_ladder[k]:
            raise ConfigError("'z_ladder' must be strictly increasing")
    if z_ladder[0] > 30.0 + 1e-12:
        raise ConfigError(f"first z interface must be <= 30 m, got {z_ladder[0]}")

    terrain_d = d.get("terrain") or {}
    if not isinstance(terrain_d, dict):
        raise ConfigError("'terrain' must be a mapping")
    mode = str(terrain_d.get("mode", "flat"))
    if mode not in ("flat", "stl"):
        raise ConfigError(
            f"terrain mode '{mode}' is not supported (use 'flat' or 'stl'); "
            "STL sampling beyond M2 is not available"
        )
    stl = terrain_d.get("stl")
    if mode == "stl" and not stl:
        raise ConfigError("terrain.mode 'stl' requires terrain.stl <path>")
    terrain = TerrainConfig(
        mode=mode,
        z=float(terrain_d.get("z", 0.0)),
        stl=str(stl) if stl else None,
    )

    # z-block expansion <= 1.2 applies to the z-ladder-derived blocks
    # (constant per column).  The top block [last interface, z_top] is the
    # terrain-dependent catch-all lid block: for flat terrain its clearance
    # is validated here, for STL terrain at build time against max(z_ground).
    thick = [z_ladder[0]] + [z_ladder[k + 1] - z_ladder[k] for k in range(len(z_ladder) - 1)]
    for k in range(len(thick) - 1):
        if thick[k + 1] > 1.2 * thick[k] + 1e-12:
            raise ConfigError(
                f"z-block expansion t_{k + 2}/t_{k + 1} = {thick[k + 1] / thick[k]:.6f} > 1.2 "
                f"(thicknesses {thick})"
            )
    if mode == "flat" and terrain.z + z_ladder[-1] >= z_top:
        raise ConfigError(
            f"z_top ({z_top}) must be above the last z interface ({terrain.z + z_ladder[-1]})"
        )

    sigma_growth = float(d.get("sigma_growth"))
    if sigma_growth <= 0:
        raise ConfigError("'sigma_growth' must be positive")

    # ---- quality thresholds ---------------------------------------------------
    q = d.get("quality") or {}
    if not isinstance(q, dict):
        raise ConfigError("'quality' must be a mapping")
    quality = QualityConfig(
        det_min=float(q.get("det_min", QualityConfig.det_min)),
        det_ratio_max=float(q.get("det_ratio_max", QualityConfig.det_ratio_max)),
        nonortho_proxy_max=float(
            q.get("nonortho_proxy_max", QualityConfig.nonortho_proxy_max)
        ),
        aspect_max=float(q.get("aspect_max", QualityConfig.aspect_max)),
    )
    if quality.det_min <= 0:
        raise ConfigError(f"quality.det_min must be > 0, got {quality.det_min}")
    if quality.det_ratio_max < 1.0:
        raise ConfigError("quality.det_ratio_max must be >= 1")
    if not (0.0 < quality.nonortho_proxy_max < 90.0):
        raise ConfigError("quality.nonortho_proxy_max must be in (0, 90) degrees")
    if quality.aspect_max < 1.0:
        raise ConfigError("quality.aspect_max must be >= 1")

    # ---- optional post-generation smoothing -----------------------------------
    sm = d.get("smoothing") or {}
    if not isinstance(sm, dict):
        raise ConfigError("'smoothing' must be a mapping")
    smoothing = SmoothingConfig(
        enabled=bool(sm.get("enabled", SmoothingConfig.enabled)),
        iterations=int(sm.get("iterations", SmoothingConfig.iterations)),
        omega=float(sm.get("omega", SmoothingConfig.omega)),
    )
    if smoothing.iterations < 0:
        raise ConfigError("smoothing.iterations must be >= 0")
    if not (0.0 < smoothing.omega <= 1.0):
        raise ConfigError("smoothing.omega must be in (0, 1]")

    # ---- optional mesh-shape tuning ------------------------------------------
    md = d.get("mesh") or {}
    if not isinstance(md, dict):
        raise ConfigError("'mesh' must be a mapping")
    mesh = MeshTuningConfig(
        plan_smooth=int(md.get("plan_smooth", MeshTuningConfig.plan_smooth)),
        plan_omega=float(md.get("plan_omega", MeshTuningConfig.plan_omega)),
        slope_lift=float(md.get("slope_lift", MeshTuningConfig.slope_lift)),
        normal_blend=float(md.get("normal_blend", MeshTuningConfig.normal_blend)),
        street_snap=float(md.get("street_snap", MeshTuningConfig.street_snap)),
    )
    if mesh.plan_smooth < 0:
        raise ConfigError("mesh.plan_smooth must be >= 0")
    if not (0.0 < mesh.plan_omega <= 1.0):
        raise ConfigError("mesh.plan_omega must be in (0, 1]")
    if mesh.slope_lift < 0.0:
        raise ConfigError("mesh.slope_lift must be >= 0")
    if not (0.0 <= mesh.normal_blend <= 1.0):
        raise ConfigError("mesh.normal_blend must be in [0, 1]")
    if mesh.street_snap < 0.0:
        raise ConfigError("mesh.street_snap must be >= 0")
    if mesh.street_snap > 0.0 and not d.get("streets_file"):
        raise ConfigError("mesh.street_snap > 0 requires 'streets_file'")

    # ---- core rotation / street alignment -------------------------------------
    core_angle_deg = float(d.get("core_angle_deg"))
    if not math.isfinite(core_angle_deg):
        raise ConfigError("core_angle_deg must be finite")
    core_angle_deg = core_angle_deg % 90.0  # a square has 90 deg symmetry
    streets_file = d.get("streets_file")
    if streets_file is not None and not isinstance(streets_file, str):
        raise ConfigError("'streets_file' must be a path string")

    return Config(
        center=center,
        core_half=core_half,
        core_nx=core_nx,
        core_ny=core_ny,
        core_grade_x=core_grade_x,
        core_grade_y=core_grade_y,
        n_sectors=n_sectors,
        n_azim=n_azim,
        rings=rings,
        n_radial_k=n_radial_k,
        z_ladder=z_ladder,
        z_top=z_top,
        sigma_growth=sigma_growth,
        terrain=terrain,
        quality=quality,
        smoothing=smoothing,
        mesh=mesh,
        core_angle_deg=core_angle_deg,
        streets_file=streets_file,
    )
