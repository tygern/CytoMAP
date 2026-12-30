# CytoMAP rewrite plan

Python (uv, FastAPI) with a React/TypeScript interface, running locally. The MATLAB version stays in
`legacy/` as the reference.

## Decisions

- Users are non-technical. A terminal command is enough at first; an installer follows soon after.
- There is no Apple Developer account or Windows signing certificate, so installers will be unsigned.
  People will have to approve the app the first time they open it, and will need instructions.
- Every existing feature will be ported.
- Old MATLAB `.mat` workspaces will not be supported.
- Neighbourhoods store the **sum** of each channel, and averages are calculated when needed. The first
  plan was to store averages, but several of MATLAB's normalisation options need the sum.
- Where MATLAB's calculation was faulty, the corrected one is the default. **Make neighbourhoods ›
  Calculation** can repeat MATLAB's "Fast" and "Slow" results.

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
- [x] **2. Gating:** editable gate tree, rectangle and polygon gates, axis scaling
- [x] **3. Core analysis:** neighbourhoods, normalisation, clustering, region colours
- [x] **4. Statistics:** heatmaps, region statistics, interactions, box plots, distances, exports
- [x] **5. Advanced:** surfaces, pseudospace, dimensionality reduction, extensions, images
- [ ] **Installer:** GitHub builds both installers, and the packaged apps pass the browser test on macOS
  and Windows. Nobody has yet run the Windows installer, or opened either app on a new computer.
- [ ] **Comparison:** run the same study through MATLAB and this version. No result has been compared
  with MATLAB yet; the tests check against known answers instead.

## Differences from MATLAB

Neighbourhoods and regions

- Edge correction uses the tissue area or volume actually covered. In MATLAB's "Fast" scan it had no
  effect.
- "Present or absent" means at least one cell. MATLAB needed more than one.
- A column that is zero everywhere stays zero, instead of becoming undefined.
- Self-organising maps, k-means and Gaussian mixtures come from different code, so regions will be
  similar but not identical. Regions are numbered by their average over all samples, not by the first
  sample.
- The number of regions is chosen using at most 10,000 rows, and the gap statistic uses 20 references.
- DBSCAN calls outliers region 0. Its regions cannot be applied to other samples.
- Using earlier regions on new samples also reuses their settings and numbering.
- Region interactions leave out region 0 unless asked.

Statistics

- Nearest neighbours are searched for within one sample, and a cell is not its own neighbour.
- Ripley's clustering is two-dimensional, with one window for all cell types unless changed.
- Dispersion uses Clark-Evans and a corrected Eberhardt index.
- Cross-correlation is divided by the number of rows. Confidence regions are chi-square ellipses.
- The decision tree is scikit-learn's, and reports its accuracy on cells it has not seen.

Other

- t-SNE, UMAP, PHATE and the rest come from different code, so points land in different places. They use
  at most 20,000 rows unless changed; the other rows stay blank. PHATE and TSCAN were written for
  CytoMAP, because the PHATE package's licence (GPL) does not suit CytoMAP's (MIT).
- Removing a cell type keeps its cells. **Samples › Delete cells without a cell type** deletes them.
- Figures are saved as PNG or SVG, not MATLAB `.fig` files.
- MATLAB's tool for copying a channel was not ported; an equation such as `[CD3]` does the same.
- An analysis can be stopped, except while t-SNE or UMAP is calculating.

## Phase 0 results

Measured on an Apple M5 Max; slower lab machines still need testing.

`frontend/e2e/plot.mjs` repeats the plot checks.

| Check | Result |
|---|---|
| FlowJo import, 9 samples x 22 gates | Rectangle gates within 1 cell of FlowJo; gates that are, or sit inside, polygons within 2% (or 5 cells) |
| Panning 1,000,000 cells in Chrome | 60 frames per second |
| Gating 1,000,000 cells | About 0.1 s |
| Packaged macOS app | Works; 462 MB, about 4 s to start; not signed for distribution |
