# CytoMAP rewrite plan

Python (uv, FastAPI) with a React/TypeScript interface, running locally. The MATLAB version stays in
`legacy/` as the reference until the rewrite reaches full feature parity.

## Decisions

- Users are non-technical. A terminal command is enough at first; an installer follows soon after.
- There is no Apple Developer account or Windows signing certificate, so installers will be unsigned.
  People will have to approve the app the first time they open it, and will need instructions.
- Every existing feature will be ported.
- Old MATLAB `.mat` workspaces will not be supported.
- Neighbourhood marker intensities are **averaged**. MATLAB's "Fast" raster scan summed them, while
  "Slow" averaged them (`legacy/CytoMAP/Analysis.m`, `raster_scan_backend`).
- Edge correction always uses the tissue area or volume actually covered. MATLAB's "Fast" scan
  skipped it, so "Corrected Density" had no effect.
- "Cell is in neighbourhood" means **at least one** cell. MATLAB required more than one.
- A legacy option will reproduce the MATLAB behaviour of the three points above.

## Design

- `cytomap.core` is pure analysis and never imports the web layer; `cytomap.io` reads and writes files;
  `cytomap.api` is a thin HTTP layer.
- Python decides gate membership; the browser only draws. Large arrays travel as Arrow, not JSON.
- The server listens only on 127.0.0.1 and requires a per-launch token, so other websites cannot use it.
- A workspace is a single `.cytomap` file: a zip of Parquet tables with a versioned JSON manifest. One
  file is easier for people to copy and share than a folder, and saving never leaves it half-written.
- CSV import treats identical rows in different files as the same cell, as MATLAB did. Unlike MATLAB,
  a channel missing from one file is kept for the other cells, and anything ignored is reported.
- TypeScript types are generated from the API: run `npm --prefix frontend run types` after changing it.

## Phases

- [x] **0. Risks:** FlowJo import, large plots, polygon gating, packaged app
- [x] **1. First slice:** CSV import, choosing files in the app, position channels, workspace save/load, CI
- [ ] **Installer:** unsigned macOS and Windows builds with instructions, quitting without a terminal
- [ ] **2. Gating:** editable gate tree, rectangle and polygon gates, axis scaling
- [ ] **3. Core analysis:** neighbourhoods, normalisation, clustering, region colours
- [ ] **4. Statistics:** heatmaps, region statistics, interactions, box/violin plots, distances, exports
- [ ] **5. Advanced:** surfaces, pseudospace, dimensionality reduction, extensions, remaining features

## Phase 0 results

Measured on an Apple M5 Max; slower lab machines still need testing.

`frontend/e2e/plot.mjs` repeats the plot checks.

| Check | Result |
|---|---|
| FlowJo import, 9 samples x 22 gates | Rectangle gates within 1 cell of FlowJo; gates that are, or sit inside, polygons within 2% (or 5 cells) |
| Panning 1,000,000 cells in Chrome | 60 frames per second |
| Gating 1,000,000 cells | About 0.1 s |
| Packaged macOS app | Works; 292 MB, about 4 s to start with 9 samples; not signed for distribution |
