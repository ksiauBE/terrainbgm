# terrainbgm (M1-M3)

Pure-Python generator of terrain-following O-grid **background** meshes for
OpenFOAM, emitted directly as `constant/polyMesh` (no blockMesh, no OpenFOAM
needed to generate). See `SPEC.md` for the authoritative specification.

## Quickstart

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,fast]"   # fast = optional rtree for trimesh ray casting
.venv/bin/python -m terrainbgm gen examples/terrain_1km.yaml -o case/constant/polyMesh
.venv/bin/python -m terrainbgm check examples/terrain_1km.yaml
.venv/bin/pytest                      # full suite: tests 1-10 (53 tests)
```

- `gen config.yaml -o case/constant/polyMesh [--emit blockmesh]` — build the
  O-grid, sample terrain if `terrain.mode: stl`, run the trilinear Jacobian
  quality gate, emit polyMesh (points/faces/owner/neighbour/boundary; patches
  `ground` wall, `atmosphere` patch, `sky` patch). Refuses to emit on FAIL.
  If the output path is `<case>/constant/polyMesh`, `gen` also creates
  `<case>/system/controlDict` and `<case>/post.foam` **if absent** (never
  overwrites), so the case opens directly in ParaView.
- `check config.yaml` — full quality report, no emit. Exit codes: 0 pass,
  1 quality fail, 2 config/terrain error.
- `stats config.yaml` — cell counts per region, quality histograms.

Examples: `examples/flat_1km.yaml` (flat terrain, legacy explicit schema) and
`examples/terrain_1km.yaml` (STL mode, 1 km radius centered on the
`terrain_final.stl` bbox center, simple schema); generated cases are in
`output/flat_1km/` and `output/terrain_1km/`.

### Simple config schema (annulus + z auto-derived)

```yaml
center: [x, y]
core_half: 150        # Cartesian core half-width
n_sectors: 24         # optional, default 24
n_azim: 6             # azimuthal cells per sector (core_nx = n_azim*n_sectors/4)
radius: 1000.0        # outer radius -> domain size
annulus:              # optional
  r1: 512.0           #   first ring radius; default: auto (clears the core square)
  growth: 1.25        #   ring radius ratio <= 1.25; intermediate rings auto-filled
  radial: auto        #   per-ring radial cell counts: "auto", an int, or a list
z:
  first: 2.0          #   first layer thickness above terrain (<= 30 m)
  growth: 1.2         #   z-block expansion <= 1.2
  layers: 10          #   terrain-following z blocks below the lid (default 8);
                      #   "lid" = auto-fill up to z.top (uses terrain z max, STL bounds for stl mode)
  top: 200.0          #   flat lid height z_top; the block between the last interface and
                      #   z.top is the lid block (catch-all, always flat)
smoothing: {enabled: true, iterations: 10, omega: 0.5}   # optional z-interface smoothing
mesh:                 # optional mesh-shape tuning (defaults off)
  plan_smooth: 8      #   laplacian passes on interior plan nodes -> organic core->annulus
                      #   transition (turbomachinery-style); outer boundary never moves,
                      #   terrain is re-sampled at the moved nodes; mesh stays all-hex
  plan_omega: 0.7
  slope_lift: 0.5     #   push upper z layers up where slope squeezes them:
                      #   h_k = z_ladder[k-1]*(1 + slope_lift*slope) for k >= 2
                      #   (first z layer keeps its nominal thickness)
  normal_blend: 0.8   #   columns follow the ground-surface normal near the ground,
                      #   blending back to vertical at the lid (xy shift capped at
                      #   half a local cell so cells cannot fold)
core_angle_deg: 25.0      # optional: rotate the core square (street alignment);
                          # if omitted and streets_file is given, derived from it
streets_file: streets.geojson   # optional: GeoJSON LineStrings or JSON polylines
                                # in the same CRS as `center` (e.g. OSM extract)
terrain: {mode: stl, stl: ../terrain_final.stl}
```

Street alignment (option B): with `streets_file` (crude street centerlines are
enough), the dominant street direction is derived (length-weighted circular
mean of segment angles mod 90 deg) and the Cartesian core is built rotated by
that angle, so street-aligned building footprints coincide with cell faces
and snap cleanly in snappyHexMesh.  The polar annulus is unchanged; the
core/annulus seam stays face-matched 1:1 (cyclic shift of the perimeter-node
mapping).  Real data: `examples/streets_osm.geojson` (bare OSM, WGS84) is converted by
`examples/fetch_osm_streets.py` (WGS84 -> Lambert 72/EPSG:31370, recentered
so the A6K reference 50.405062, 4.440837 lands at (0,0), north = +Y) into
`examples/osm_charleroi_stl.geojson`, the vehicular streets into
`examples/streets_charleroi.geojson` (1622 ways), plus
`examples/streets_charleroi.vtk` (legacy VTK line set, z=0) for a quick
ParaView check against the mesh.  The real network around A6K is dominated
by ~57.3 deg (mod 90), so `examples/terrain_1km_streets.yaml` derives
`core_angle_deg = 57.288` from it.  `examples/streets_synthetic.geojson` is
a synthetic demo.

The legacy explicit form (`rings` + `n_radial_k`, `z_ladder` + `z_top`) is
still accepted; mixing the two forms for the same section is a config error.

## Layout (M1+M2)

```
src/terrainbgm/
  config.py       dataclasses + YAML/JSON loading & validation
  lattice.py      O-grid plan lattice (core + annulus), face matching
  terrain.py      STL loading (trimesh / numpy fallback), ray casting,
                  height-field assertion, 0.5x-spacing low-pass, slope
  columns.py      column construction: blocks per column on the z interfaces
  surfaces.py     smoothed-surface ladder S_k = lowpass(z_ground, sigma_k),
                  monotonicity invariant (envelope), min_thickness
  adapt.py        adaptive per-node sigma (measured halving, log-smoothed
                  multiplier field, floor 0.25) + quality-gate feedback;
                  AdaptError only on negative volume / unsatisfiable ladder
  smooth.py       optional post-generation Laplacian smoothing of the interior
                  z interfaces (opt-in via `smoothing:` in the config);
                  boundaries (ground / lid / outer ring) never move, surfaces
                  are reprojected onto the ladder, and the smoothed mesh is
                  kept only if the Jacobian gate does not get worse
  quality.py      trilinear Jacobian gate (8 corners + 8 Gauss points) + metrics
  polywriter.py   face/owner/neighbour topology, direct polyMesh emission, verifier
  iofmt.py        chunked numpy FoamFile text I/O (v2606 ASCII, %.12g)
  blockmesh.py    blockMeshDict debug emitter (--emit blockmesh)
  cli.py          gen / check / stats
tests/            test_lattice (8.1), test_terrain (8.5), test_surfaces (8.4),
                  test_quality, test_polywriter (8.2, 8.3, 8.6, 8.7),
                  test_acceptance (CLIFF-lite 30 deg, CLIFF-60, VALLEY,
                  OVERHANG-CLIFF 8.8-8.10)
```

## M3: terrain-following surfaces (done)

Instead of normal extrusion, block interfaces are a smoothed-surface ladder:
`S_0 = z_ground` exactly, `S_k = gaussian_lowpass(z_ground, sigma_k)` with
`sigma_k(n) = max(1.5 * growth^k * spacing(n), t_k / tan(45 deg))`, capped so
the smoothing drop cannot eat the block thickness; `B_k = S_k + z_ladder[k-1]`,
`B_K = z_top` flat. Monotonicity `B_{k+1} - B_k >= min_thickness`
(= 2 x smallest plan cell) is enforced by a forward envelope and by locally
reducing sigma where the nominal ladder would violate it (adapt.py). The
quality gate then feeds FAIL cells back into sigma; the generator never emits
a mesh with negative-volume cells (vertical columns: det(J) = det2D x block
thickness, so monotonicity implies det > 0).

Real-terrain 1 km case (`examples/terrain_1km.yaml`, simple schema:
`core_half: 150`, `radius: 1000`, `z: {first: 2.0, layers: lid, top: 400}`,
smoothing + full mesh tuning on): 135,451 points / 127,008 cells /
389,376 faces, quality gate PASS (FAIL 0, WARN 7; det_min 56.2, det_ratio
max 8.80, non-ortho proxy max 64.7 deg, near-ground aspect 31.9), `check`
exit 0, byte-identical on regeneration. First z-layer nominal 2 m
(untouched by smoothing). Earlier variants: without mesh tuning
85,548 pts / 77,616 cells (non-ortho 42.6 deg); fine 2 m core, z_top 400:
123,138 pts / 115,056 cells.
