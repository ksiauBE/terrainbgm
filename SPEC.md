# terrainbgm: terrain-following O-grid background mesh generator (Python)

## 0. Goal

A pure-Python generator that emits a valid OpenFOAM **polyMesh** directly
(no blockMesh involved) for a cylindrical, terrain-following, pure-hex
background mesh: Cartesian core centered on the city + polar annulus out to
a circular boundary, refined near ground and near center, coarse far and
high, with progressive terrain-to-flat vertical blending. No meshing
libraries, no OpenFOAM required; all quality guarantees are proven in
Python before emission.

## 1. Non-goals

- No building meshing, no snappyHexMesh dict generation (later stage).
- No OpenFOAM execution: the tool runs entirely on a local computer without
  OpenFOAM installed. OpenFOAM-based validation tests exist but auto-skip
  when OpenFOAM is absent (the normal case).
- No GUI, no network, no third-party packages beyond numpy/scipy/pyyaml/
  trimesh.

## 2. Environment

**One profile: a local computer with Python 3.12 in PATH, no OpenFOAM,
no modules, no network.** Everything the tool does — gen/check/stats —
must work in this profile alone.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m terrainbgm gen config.yaml -o case/constant/polyMesh
```

- Project deps (pyproject.toml): numpy, scipy, pyyaml, trimesh.
  Dev deps: pytest. `python_requires >= 3.12`.
- Run python/tests via venv binaries, no activation needed:
  `.venv/bin/pytest`, `.venv/bin/python -m terrainbgm ...`.
- The generated polyMesh targets the ESI/Keysight OpenFOAM v2606 format
  (consumed later, on whichever machine has OpenFOAM). Format details are
  version-sensitive; the spec targets v2606 explicitly.
- Layout:

```
terrainbgm/
  pyproject.toml
  src/terrainbgm/
    __init__.py
    config.py        # dataclasses + YAML/JSON config loading & validation
    lattice.py       # O-grid node lattice (core + annulus)
    terrain.py       # STL sampling with spacing-matched low-pass
    surfaces.py      # smoothed-surface ladder S_k, monotonicity, adaptive sigma
    columns.py       # column construction (blocks per column, z ladder)
    quality.py       # trilinear Jacobian, inversion & quality metrics
    adapt.py         # adaptive-sigma solver for failed blocks
    polywriter.py    # direct polyMesh emission (points/faces/owner/neighbour/boundary)
    blockmesh.py     # optional blockMeshDict emitter (debug mode only)
    iofmt.py         # chunked high-speed FoamFile text I/O (numpy-based)
    cli.py           # CLI: gen / check / stats
  tests/
    test_lattice.py
    test_terrain.py
    test_surfaces.py
    test_quality.py
    test_polywriter.py
    test_acceptance.py   # cliff case and friends
```

## 3. Domain model

Parameters (all in `config.py` dataclasses, validated ranges):

- `center: (x, y)` city center; `core_half: float` half-width of Cartesian core.
- `core_nx, core_ny`: core cell counts; `core_grade_x/y <= 1.2` expansion
  ratio from center to edge (symmetric grading).
- `n_sectors`: multiple of 12 (default 24), sector angle 360/n_sectors <= 15 deg.
- `rings: list[float]`: radii r_1..r_M, geometric growth ratio <= 1.25.
- `n_azim`: azimuthal cell count per sector (same for all rings and the core
  boundary; conformality requirement, see 4.3).
- `n_radial_k`: radial cell count per ring k (free per ring).
- `z_ladder: list[float]`: nominal interface heights above local terrain
  (m), first interface <= 30 m, expansion between z-blocks <= 1.2;
  `z_top`: flat lid height above sea level.
- `sigma_growth`: base rate for surface smoothing ladder.
- Quality thresholds: `det_min > 0`, `det_ratio_max`, `nonortho_proxy_max`
  (deg), `aspect_max` (near-ground only).

## 4. Geometry construction

### 4.1 Node lattice (lattice.py)

- Core: `core_nx x core_ny` cells, graded symmetric in x and y.
- Annulus: sectors x rings of wedge-block columns; ring radii geometric.
- Each lattice column gets: a plan-view footprint (4 corner points), and the
  column's per-level vertex slots (see 4.3).

### 4.2 Terrain acquisition (terrain.py)

- Primary input: an **STL triangulated terrain surface** (what the
  upstream geo-prep stage produces). Raster (GeoTIFF/ASCII grid) support
  is an optional secondary path, not required.
- Sampling: vertical ray casting onto the STL at each lattice node, via
  trimesh (in the venv), with a bundled pure-numpy ray caster as fallback
  so the core has no hard trimesh dependency.
- Anti-alias rule: before sampling, apply a Gaussian low-pass to the
  sampled heights with sigma = 0.5 x local node spacing (per ring).
  Rationale: node spacing grows with radius, so far-field terrain detail
  is physically unresolvable anyway; this is the "decimation" step, done
  as sampling, not as a mesh op.
- Height-field assertion: the STL must be single-valued in z (no
  overhangs, each (x,y) has exactly one surface intersection per cast).
  Overhang triangles are a hard input error: the surface ladder requires
  a well-defined z_ground(x,y).
- Output: `z_ground(x, y)` array on lattice nodes + `slope(x, y)`.

### 4.3 Vertical ladder (surfaces.py, columns.py)

Replace normal extrusion with a smoothed-surface ladder (injective by
construction):

1. `S_0 = z_ground` (exact terrain).
2. `S_k = gaussian_filter(z_ground, sigma_k)`, sigma_k = sigma_0 x
   growth^k with sigma_0 ~ 1.5 x max(node_spacing) and growth tied to layer
   thickness (sigma_k >= thickness_k / tan(theta_max_allowed)).
3. Block interfaces: `B_0 = S_0`; `B_k(x,y) = S_k(x,y) + h_k_offset` for
   k = 1..K-1 where h_k_offset are cumulative nominal heights; `B_K = z_top`
   (flat, sigma = infinity).
4. Column blocks: block k spans [B_k, B_k+1]; its 8 corners sit on the two
   surfaces; trilinear interpolation fills the interior of each cell.
5. Monotonicity invariant (assert, never emit without it):
   `B_k+1(x,y) - B_k(x,y) >= min_thickness(x,y)` everywhere, with
   min_thickness ~ 2 x near-ground cell size. If violated: adapt.py bumps
   sigma_k locally until satisfied (this is the adaptive quality mechanism,
   replacing "extrude along normals").

Conformality rules (assert in lattice.py):
- Neighboring rings share identical azimuthal subdivision and identical
  z-ladder (same number of z-blocks; radial direction is free per ring).
- Core square edge subdivision == azimuthal cells of the sectors spanning
  that edge (O-grid seam bookkeeping; unit-tested by face-matching counts).
- Shared vertices are deduplicated by exact coordinate key; every block
  interface must be face-matched 1:1 (write a face-matching verifier).

### 4.4 Grading

- Core XY: symmetric expansion from center, per-axis.
- Radial: per-ring ratio (cell size grows outward with ring, ratio <= 1.25).
- Z: per-block expansion <= 1.2, near-ground blocks near 1.0.
- All grading lives in the lattice/column specs; no castellated anything.

## 5. Quality validation (quality.py) — the heart of the project

Since no OpenFOAM is available to lean on, the internal gate is the only
gate. For every cell, given its 8 corner vertices:

1. Trilinear map J(xi, eta, zeta); determinant at all 8 corners AND all 8
   Gauss points. Assert det > 0 (this is the negative-volume guarantee:
   proven in Python, because checkMesh cannot be run here).
2. Metrics per cell: det_ratio = max/min det (proxy for volume
   distortion), face non-orthogonality proxy (max angle between face
   normal and cell-center connector, same formula class as checkMesh),
   near-ground aspect ratio.
3. Verdicts: PASS / WARN / FAIL with per-cell location info; FAIL cells
   are fed to adapt.py (bump local sigma, re-verify; hard cap on
   iterations, then raise with a report, never emit an invalid mesh).

## 6. Emission (polywriter.py, primary; blockmesh.py, debug)

Primary output is a **direct polyMesh**, written by Python. snappyHexMesh
and solvers read constant/polyMesh/ as-is, on whatever machine has
OpenFOAM — this tool needs no OpenFOAM to produce it.

- `points`: all deduplicated lattice vertices, meters, writePrecision 10-12.
- `faces` + `owner`/`neighbour`: face vertex order gives the normal pointing
  away from the owner; internal faces sorted with owner < neighbour
  (upper-triangular addressing).
- `boundary`: `ground` (wall), `atmosphere` (cylinder lateral, patch),
  `sky` (lid, patch), contiguous face ranges at the tail of the faces list.
- Cell ordering: column-major by lattice position (cache-friendly for the
  later SHM stage and for parallel decomposition).
- I/O: `iofmt.py` writes via chunked numpy string formatting; a 10-20M-cell
  mesh must emit in < 120 s ASCII (fallback: polyMesh binary format).
- `--emit blockmesh` debug mode keeps the blockMeshDict emitter working.
- Determinism: same config + same terrain -> byte-identical files.

## 7. CLI

```
python -m terrainbgm gen config.yaml -o case/constant/polyMesh [--emit blockmesh]
python -m terrainbgm check config.yaml        # full quality report, no emit on FAIL
python -m terrainbgm stats config.yaml        # cell counts per region, quality histograms
```

Exit codes: 0 pass, 1 quality fail, 2 config/terrain error.

## 8. Test list

All tests run on the local profile with no OpenFOAM. Two tests are marked
optional and auto-skip if an `openfoam` binary ever appears on PATH.

Unit (tests/, fast, synthetic):
1. Lattice: conformal face counts at core/annulus seam; vertex dedup;
   sector angles; ring growth bound.
2. Flat terrain end-to-end: emitted polyMesh parses, cell count ==
   product of subdivisions, all Jacobians positive.
3. Grading: emitted cell-size progression matches config ratios.
4. Surfaces: sigma ladder monotonicity on a Gaussian hill; on a step.
5. Terrain sampler: ray-cast correctness on synthetic STLs (flat plane,
   affine tilt, Gaussian hill, step); low-pass strength vs ring spacing;
   height-field assertion rejects an overhang STL.
6. polyMesh structural tests: Euler consistency (faces = 2 x cells +
   boundary faces), owner < neighbour everywhere, face normals point away
   from owner, boundary ranges contiguous and exhaustive, every face used
   by exactly 1 (boundary) or 2 (internal) cells.
7. blockMeshDict golden-file test for the debug emitter (small config).

Acceptance (test_acceptance.py, the spec the code must satisfy):

8. CLIFF-60: synthetic terrain with a 60 deg scarp crossing the domain,
   2 m core cells. Requirements: zero negative-volume cells, non-ortho
   proxy max < 65 deg, no adaptive-sigma failure, cell count within 20% of
   analytic estimate.
9. VALLEY: Gaussian valley (bowl) + ridge at inlet sector. Same thresholds,
   plus: far-ring cells >= 8 m, core cells <= 2 m, z cell at lid >= 20 m.
10. OVERHANG-CLIFF: terrain step exceeding 70 deg locally (overhang-free
    but near-vertical). Generator must not raise; may degrade cells in a
    band, thresholds relaxed by a documented margin.
11. PARITY (optional, auto-skips without OpenFOAM): for one small
    flat-terrain config, direct polyMesh vs blockMesh output must yield
    identical checkMesh stats (cells, points, boundary faces,
    non-orthogonality).
12. ROUND-TRIP (optional, auto-skips without OpenFOAM): run checkMesh on
    the directly emitted CLIFF-60 polyMesh; require max non-orthogonality
    < 70, zero negative-volume errors, zero addressing/ordering warnings,
    mesh bounds equal domain bounds.

## 9. Milestones (do them in this order, tests green before moving on)

- M1: config + lattice + flat-terrain direct polyMesh emission
  (polywriter.py + iofmt.py) + Jacobian checker + tests 1-3, 6, 7.
- M2: terrain.py (STL ray-cast sampling on synthetic hill/step STLs) +
  straight-z columns + test 5; CLIFF-lite at 30 deg passes.
- M3: surfaces.py ladder + adapt.py + tests 4, 8-10.
- M4: `stats`/`check` CLI polish, blockMeshDict debug emitter, optional
  tests 11-12, performance: a 10-20M-cell mesh generated and emitted
  in < 120 s single-threaded numpy.

## 10. Definition of done

- `check` passes on CLIFF-60, VALLEY and OVERHANG-CLIFF with the thresholds
  above; the full suite is green **on the local profile only** (Python 3.12,
  no OpenFOAM, no modules, no network); tests 11-12 either pass where
  OpenFOAM exists or auto-skip cleanly; README with a 5-line quickstart
  using the venv commands above, and one picture of the VALLEY case
  cross-section.

## 11. Contract with stage-2 snappyHexMesh (buildings)

This generator produces the background only; buildings are added later by
snappyHexMesh, on whatever machine has an OpenFOAM environment — this tool
neither knows nor needs it. The background must therefore guarantee, and
this section is a requirement, not a note:

- `ground` patch faces lie exactly on the terrain surface, so SHM never
  snaps to terrain: its `geometry` lists building STLs only, and castellated
  refinement preserves terrain conformity automatically.
- `atmosphere` (cylinder lateral) and `sky` (lid) are single- or
  n_sector-split patches ready for `atmBoundaryLayerInletVelocity` on all
  sides (circular inlet/outlet, any wind direction).
- An obvious `locationInMesh` probe point (highest cell center above the
  steepest terrain in the domain, clear of buildings) is reported in
  `stats` output for the SHM stage to use.
- Background quality bounds (non-ortho proxy < 65 deg, zero inverted cells)
  are stricter than SHM's default `meshQualityControls`, so SHM never
  attempts to "repair" background cells and disturb the body-fitted surface.
- Documented guidance for stage-2 users: building STLs must be sunk
  0.5-1 m below the terrain surface to prevent castellation leaks at
  building bases on sloped ground.