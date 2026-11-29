"""CLI: gen / check / stats (SPEC 7).

Exit codes: 0 pass, 1 quality fail, 2 config/terrain error.

    python -m terrainbgm gen config.yaml -o case/constant/polyMesh [--emit blockmesh]
    python -m terrainbgm check config.yaml
    python -m terrainbgm stats config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("terrainbgm")


class _ElapsedFormatter(logging.Formatter):
    def format(self, record):
        record.elapsed = f"{record.relativeCreated / 1000.0:8.1f}s"
        return super().format(record)


def _setup_logging(quiet: bool) -> None:
    if not logger.handlers:  # idempotent across repeated main() calls (tests)
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(_ElapsedFormatter("[%(elapsed)s] %(message)s"))
        logger.addHandler(h)
        logger.propagate = False
    logger.setLevel(logging.WARNING if quiet else logging.INFO)

from . import iofmt
from .adapt import AdaptError, solve_adaptive
from .blockmesh import emit_blockmesh
from .columns import build_mesh
from .config import ConfigError, load_config
from .lattice import LatticeError, build_plan_lattice
from .polywriter import emit_polymesh
from .quality import FAIL, quality_report
from .terrain import TerrainError, sample_terrain

# Default system/controlDict for ParaView readability (written only if absent).
_CONTROL_DICT_BODY = """application     pimpleFoam;

startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         100;

deltaT          1;

writeControl    timeStep;
writeInterval   20;
purgeWrite      0;

writeFormat     ascii;
writePrecision  6;
timeFormat      fixed;
timePrecision   6;

adjustTimeStep  no;

runTimeModifiable yes;
"""


def _case_root(outdir: Path) -> Path:
    """Map an output path like <case>/constant/polyMesh to <case>."""
    p = Path(outdir).resolve()
    while p.name in ("polyMesh", "constant") and p.parent != p:
        p = p.parent
    return p


def ensure_case_files(case_dir: str | Path) -> list[str]:
    """Create system/controlDict and post.foam if not present (ParaView).

    Never overwrites an existing controlDict — users may customize it.
    Returns the list of files written.
    """
    case_dir = Path(case_dir)
    written: list[str] = []
    cd = case_dir / "system" / "controlDict"
    if not cd.exists():
        cd.parent.mkdir(parents=True, exist_ok=True)
        cd.write_text(
            iofmt.foam_header("dictionary", "controlDict", location='"system"')
            + _CONTROL_DICT_BODY
            + iofmt.FOOTER,
            newline="\n",
        )
        written.append(str(cd))
    foam = case_dir / "post.foam"
    if not foam.exists():
        foam.write_text("", newline="\n")
        written.append(str(foam))
    return written


def _build(cfg_path: str):
    """Full M3 pipeline: config -> plan -> terrain sample -> adaptive ladder
    (stl mode) -> mesh.  Returns (cfg, terrain, mesh, adapt_report)."""
    logger.info("loading config %s", cfg_path)
    cfg = load_config(cfg_path)
    logger.info("building plan lattice (core %dx%d, %d sectors x %d azim, %d rings)",
                cfg.core_nx, cfg.core_ny, cfg.n_sectors, cfg.n_azim, cfg.n_rings)
    plan = build_plan_lattice(cfg)
    logger.info("plan lattice: %d points, %d cells", plan.n_plan_points, plan.n_plan_cells)
    if cfg.mesh.plan_smooth > 0:
        from .smooth import smooth_plan_xy

        logger.info("plan smoothing: %d laplacian passes, omega=%.3g (organic core->annulus transition)",
                    cfg.mesh.plan_smooth, cfg.mesh.plan_omega)
        plan = smooth_plan_xy(plan, cfg.mesh.plan_smooth, cfg.mesh.plan_omega)
        logger.info("plan smoothed: %d points, %d cells (terrain re-sampled at moved nodes)",
                    plan.n_plan_points, plan.n_plan_cells)
    if cfg.mesh.street_snap > 0.0:
        from .smooth import smooth_plan_to_streets
        from .streets import street_segments_array

        p1, p2 = street_segments_array(cfg.streets_file)
        logger.info("street snap: %d street segments from %s", p1.shape[0], cfg.streets_file)
        plan = smooth_plan_to_streets(
            plan, p1, p2, cfg.mesh.street_snap, cfg.mesh.plan_smooth or 6, cfg.mesh.plan_omega
        )
        logger.info("street-snapped plan: %d points, %d cells (terrain re-sampled at moved nodes)",
                    plan.n_plan_points, plan.n_plan_cells)
    terrain = None
    adapt_report = None
    if cfg.terrain.mode == "stl":
        logger.info("sampling terrain from %s on %d nodes", cfg.terrain.stl, plan.n_plan_points)
        terrain = sample_terrain(cfg.terrain.stl, plan)
        logger.info("adaptive ladder: %d z levels", cfg.n_z)
        ladder, mesh, adapt_report = solve_adaptive(cfg, plan, terrain)
        if cfg.smoothing.enabled:
            from .smooth import smooth_mesh

            logger.info("laplacian smoothing: %d iterations, omega=%.3g",
                        cfg.smoothing.iterations, cfg.smoothing.omega)
            ladder, mesh, smooth_info = smooth_mesh(cfg, plan, terrain, ladder)
            print(smooth_info.summary())
    else:
        mesh = build_mesh(cfg, plan=plan)
    logger.info("mesh built: %d points, %d cells", mesh.points.shape[0], mesh.n_cells)
    return cfg, terrain, mesh, adapt_report


def _print_terrain(terrain) -> None:
    if terrain is None:
        return
    print(
        f"terrain: {terrain.stl} ({terrain.n_triangles} tris) "
        f"z_ground=[{terrain.z_min:.6g}, {terrain.z_max:.6g}] "
        f"max slope={float(terrain.slope.max()):.4f} ({np.degrees(np.arctan(float(terrain.slope.max()))):.1f} deg)"
    )


def _print_report(cfg, mesh, report) -> None:
    q = cfg.quality
    print(report.summary())
    print(
        f"thresholds: det_min>{q.det_min:g} det_ratio_max={q.det_ratio_max:g} "
        f"nonortho_proxy_max={q.nonortho_proxy_max:g} deg aspect_max={q.aspect_max:g}"
    )
    if report.n_fail:
        cells = np.array(report.worst_fail_cells)
        print(f"FAIL cells (worst by det_min): {cells.tolist()}")
        for c in cells[:10]:
            print(
                f"  cell {int(c)}: region={'core' if mesh.cell_region[c] == 0 else 'annulus'} "
                f"ring={int(mesh.cell_ring[c])} sector={int(mesh.cell_sector[c])} "
                f"zblock={int(mesh.cell_zblock[c])} "
                f"det_min={report.det_min[c]:.6g} det_ratio={report.det_ratio[c]:.6g} "
                f"nonortho={report.nonortho_deg[c]:.3f}deg"
            )


def cmd_gen(args: argparse.Namespace) -> int:
    try:
        cfg, terrain, mesh, adapt_report = _build(args.config)
    except (ConfigError, LatticeError, TerrainError) as e:
        print(f"config/terrain error: {e}", file=sys.stderr)
        return 2
    except AdaptError as e:
        print(f"adaptive-sigma failure: {e}", file=sys.stderr)
        return 1
    _print_terrain(terrain)
    if adapt_report is not None:
        print(adapt_report.summary())
    logger.info("running trilinear Jacobian quality gate on %d cells", mesh.n_cells)
    report = quality_report(mesh, cfg)
    logger.info("quality gate: PASS=%d WARN=%d FAIL=%d", report.n_pass, report.n_warn, report.n_fail)
    if report.n_fail:
        print("QUALITY FAIL — refusing to emit (SPEC 5: never emit an invalid mesh)")
        _print_report(cfg, mesh, report)
        return 1
    if args.emit == "blockmesh":
        outdir = Path(args.output)
        target = outdir.parent / "blockMeshDict" if outdir.name == "polyMesh" else outdir / "blockMeshDict"
        stats = emit_blockmesh(mesh, cfg, target)
        print(f"wrote blockMeshDict (debug) -> {target}")
        print(
            f"blocks={stats['blocks']} vertices={stats['vertices']} "
            f"cells={mesh.n_cells} (blockMesh cells = sum of block subdivisions)"
        )
        _print_report(cfg, mesh, report)
        written = ensure_case_files(_case_root(outdir))
        for w in written:
            print(f"wrote case file (was absent) -> {w}")
        return 0
    logger.info("emitting polyMesh -> %s", args.output)
    stats = emit_polymesh(mesh, cfg, args.output)
    print(f"wrote polyMesh -> {args.output}")
    print(
        f"points={stats['points']} cells={stats['cells']} faces={stats['faces']} "
        f"(internal={stats['internal_faces']}, boundary={stats['boundary_faces']}: "
        f"ground={stats['ground_faces']} atmosphere={stats['atmosphere_faces']} "
        f"sky={stats['sky_faces']})"
    )
    _print_report(cfg, mesh, report)
    written = ensure_case_files(_case_root(Path(args.output)))
    for w in written:
        print(f"wrote case file (was absent) -> {w}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    try:
        cfg, terrain, mesh, adapt_report = _build(args.config)
    except (ConfigError, LatticeError, TerrainError) as e:
        print(f"config/terrain error: {e}", file=sys.stderr)
        return 2
    except AdaptError as e:
        print(f"adaptive-sigma failure: {e}", file=sys.stderr)
        return 1
    _print_terrain(terrain)
    if adapt_report is not None:
        print(adapt_report.summary())
    report = quality_report(mesh, cfg)
    _print_report(cfg, mesh, report)
    print("check: PASS" if report.n_fail == 0 else "check: FAIL")
    return 0 if report.n_fail == 0 else 1


def cmd_stats(args: argparse.Namespace) -> int:
    try:
        cfg, terrain, mesh, adapt_report = _build(args.config)
    except (ConfigError, LatticeError, TerrainError) as e:
        print(f"config/terrain error: {e}", file=sys.stderr)
        return 2
    except AdaptError as e:
        print(f"adaptive-sigma failure: {e}", file=sys.stderr)
        return 1
    _print_terrain(terrain)
    if adapt_report is not None:
        print(adapt_report.summary())
    report = quality_report(mesh, cfg)
    n_z = mesh.n_z
    core_cells = int((mesh.cell_region == 0).sum())
    print(f"config: {args.config}")
    print(f"center={cfg.center} core_half={cfg.core_half} core={cfg.core_nx}x{cfg.core_ny} "
          f"n_sectors={cfg.n_sectors} n_azim={cfg.n_azim} rings={list(cfg.rings)} "
          f"n_radial_k={list(cfg.n_radial_k)} n_z={n_z} z_top={cfg.z_top}")
    print(f"points={mesh.n_points} cells={mesh.n_cells} (core={core_cells} annulus={mesh.n_cells - core_cells})")
    for k in range(1, cfg.n_rings + 1):
        n = int((mesh.cell_ring == k).sum())
        print(f"  ring {k} (r={cfg.rings[k-1]:g}): cells={n}")
    print("quality:")
    print("  " + report.summary().replace("\n", "\n  "))
    for name, arr in (
        ("det_ratio", report.det_ratio),
        ("nonortho_deg", report.nonortho_deg),
    ):
        qs = np.percentile(arr, [50, 90, 99, 100])
        print(f"  {name} percentiles [50,90,99,100]: {np.array2string(qs, precision=4)}")
    asp = report.aspect[~np.isnan(report.aspect)]
    if asp.size:
        print(f"  near-ground aspect max={asp.max():.4f}")
    print("locationInMesh probe: n/a in M1 (needs terrain sampling, M2/M3)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="terrainbgm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen", help="generate mesh and emit polyMesh")
    p.add_argument("config")
    p.add_argument("-o", "--output", required=True, help="output polyMesh dir")
    p.add_argument("--emit", choices=["poly", "blockmesh"], default="poly")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress logging")
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("check", help="full quality report, no emit on FAIL")
    p.add_argument("config")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("stats", help="cell counts per region, quality histograms")
    p.add_argument("config")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=cmd_stats)

    args = ap.parse_args(argv)
    _setup_logging(getattr(args, "quiet", False))
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
