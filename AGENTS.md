- Pure functions where possible: lattice/terrain/surfaces/quality take and
  return numpy arrays or frozen dataclasses; no global state.
- Never emit a polyMesh that has not passed the Jacobian gate.
- Target runtime is a plain local Python 3.12 with no OpenFOAM installed:
  never add a code path, test or setup step that requires OpenFOAM; where
  OpenFOAM validation would help (tests 11-12), write it to auto-skip when
  `openfoam` is not on PATH.
- Python runs from the venv: use `.venv/bin/pytest`,
  `.venv/bin/python -m terrainbgm ...`; never pip-install outside the venv.
- No new dependencies without justification; numpy/scipy/stdlib first.
- Every geometric helper gets a property test with a synthetic case.
- Determinism rule: no dict/set ordering in outputs; sort keys explicitly.