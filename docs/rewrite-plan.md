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
  Calculation** can repeat MATLAB's "Fast" and "Slow" scans.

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
- [x] **Review:** `docs/review-2026-12-30.md` lists the faults found by testing against MATLAB's source and
  real samples, which have since been fixed
- [ ] **Comparison:** run the same study through MATLAB and this version. No result has been compared
  with MATLAB yet; the tests check against known answers instead.

## Differences from MATLAB

Neighbourhoods and regions

- "Density inside the tissue" divides by the part of each neighbourhood that is inside an outline of
  the tissue. MATLAB divided by the hull of the cells found, which made sparse areas look several times
  too dense, and its "Fast" scan did not correct at all.
- All samples analysed together get neighbourhoods of the same shape. MATLAB decided for each sample
  between spheres and columns, so nearly identical sections could differ.
- Cells without a value for a marker are left out of its averages, instead of counting as 0.
- Neighbourhoods show distances and other channels as an average for each cell, not a sum.
- "Present or absent" works. In MATLAB it did nothing, because of a spelling difference.
- A column that is the same everywhere becomes zero when standardised, instead of undefined.
- Self-organising maps, k-means and Gaussian mixtures come from different code, so regions will be
  similar but not identical. The Gaussian mixture adapts to the size of the values; MATLAB's fixed
  setting merged regions that differ by small fractions.
- Regions are numbered by their average over all samples, not by the first sample.
- The number of regions is chosen using at most 10,000 rows, and the gap statistic uses 20 references.
- DBSCAN calls outliers region 0. Its regions cannot be applied to other samples.
- Using earlier regions on new samples also reuses their settings and numbering.
- Region interactions leave out region 0 unless asked.

Statistics

- "Compare channels" normalises over all of the chosen cells. MATLAB normalised each cell type by
  itself, which removed the differences being compared.
- Nearest neighbours are searched for within one sample, a cell is not its own neighbour, and expected
  values come from each sample's own mixture.
- Ripley's clustering is two-dimensional and is compared with cells chosen at random from the same
  tissue. It uses one window for all cell types unless changed.
- Dispersion uses Clark-Evans, corrected for the tissue's edges, and a corrected Eberhardt index.
- The volume of a thin section is its area times its thickness.
- Cross-correlation is divided by the number of rows. Confidence regions are chi-square ellipses.
- Samples without a value, or without regions, are left out of prevalence correlations.
- Region statistics show the average for each cell unless "Sum" is chosen, which is what MATLAB showed.
- P-values treat each row as independent, although neighbouring rows are not. They are not corrected for
  the number of comparisons.
- The decision tree is scikit-learn's, and reports its accuracy on cells it has not seen.

Surfaces and distances

- Distance to a surface is measured to its nearest edge. MATLAB measured to its nearest corner.
- Cutting one surface with another follows both outlines exactly in 2D.
- Random cells have no values except their position.
- Surfaces are made for each sample separately. MATLAB pooled the samples on the plot.

Other

- t-SNE, UMAP, PHATE and the rest come from different code with different default settings, so points
  land in different places. They use at most 20,000 rows unless changed; the other rows stay blank.
  PHATE and TSCAN were written for CytoMAP, because the PHATE package's licence (GPL) does not suit
  CytoMAP's (MIT).
- Removing a cell type keeps its cells. **Samples > Delete cells without a cell type** deletes them.
- Making a sample from some cell types keeps every cell type of the cells it copies.
- Figures are saved as pictures, not MATLAB `.fig` files.
- MATLAB's script for copying a channel inside one particular Imaris file was not ported.
- An analysis can be stopped between steps, but not in the middle of one, such as while t-SNE, UMAP or
  locally linear embedding is calculating.
- If an analysis fails or is stopped, the samples are left as they were.

## Phase 0 results

Measured on an Apple M5 Max; slower lab machines still need testing.

`frontend/e2e/plot.mjs` repeats the plot checks.

| Check | Result |
|---|---|
| FlowJo import, 9 samples x 22 gates | Rectangle gates within 1 cell of FlowJo; gates that are, or sit inside, polygons within 2% (or 5 cells) |
| Panning 1,000,000 cells in Chrome | 60 frames per second |
| Gating 1,000,000 cells | About 0.1 s |
| Packaged macOS app | Works; 462 MB, about 4 s to start; not signed for distribution |
