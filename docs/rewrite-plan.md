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
- [x] **Comparison:** `matlab-check/` runs the original in MATLAB and compares every number. Import, distances
  between cell types, neighbourhoods, normalising, region statistics, interactions, correlation,
  cellularity, surfaces, Ripley's L, pseudospace, principal components, TSCAN and reading Imaris images
  agree, apart from the differences below. t-SNE, UMAP, PHATE, locally linear embedding and the gap
  statistic can only be compared by their overall pattern. The image was a made-up one, and dispersion,
  nearest neighbours and Hessian locally linear embedding have not been compared.

## Differences from MATLAB

Neighbourhoods and regions

- **The original mixes up neighbourhoods that are centred on cells.** It works out several at a time, then
  puts their averages and cell counts back in the wrong rows and columns. Only their positions, sizes and
  numbers of cells are right. Doing one at a time gives the same numbers as this version. Regions found
  from such neighbourhoods in the original cannot be relied on.
- "Density inside the tissue" divides by the part of each neighbourhood that is inside an outline of
  the tissue. MATLAB divided by the hull of the cells found, which made sparse areas look several times
  too dense, and its "Fast" scan did not correct at all.
- All samples analysed together get neighbourhoods of the same shape. MATLAB decided for each sample
  between spheres and columns, so nearly identical sections could differ.
- Cells without a value for a marker are left out of its averages, instead of counting as 0. A neighbourhood
  where no cell has a value is blank, even in scans that otherwise repeat MATLAB's averages.
- The automatic distance for DBSCAN is the same whatever order the cells and channels are listed in.
- Plots, gates and tables of neighbourhoods show the average of a channel for each cell. MATLAB's "Fast"
  scan showed sums there, and its "Slow" scan showed averages.
- "Present or absent" works. In MATLAB it did nothing, because of a spelling difference.
- A column that is the same everywhere becomes zero when standardised, instead of undefined.
- Self-organising maps, k-means and Gaussian mixtures come from different code, so regions will be
  similar but not identical. The Gaussian mixture adapts to the size of the values; MATLAB's fixed
  setting merged regions that differ by small fractions.
- Regions are numbered by their average over all samples, not by the first sample.
- The number of regions is chosen using at most 10,000 rows, and the gap statistic uses 20 references.
- DBSCAN treats distances that differ from its limit only by rounding as within it.
- DBSCAN calls outliers region 0. Its regions cannot be applied to other samples.
- Using earlier regions on new samples also reuses their settings, numbering and scale, so each
  neighbourhood gets the same region whichever other samples are chosen. MATLAB worked out the scale
  again each time.
- Making neighbourhoods again clears the regions that cells got from the old ones.
- A cell that measures 0 is clustered like any other. MATLAB left such cells out.
- Cells outside every neighbourhood have no region, and depth is ignored for neighbourhoods that go
  through the whole thickness. MATLAB used the nearest centre in 3D, however far away.
- Fold change from the mean and fraction of the maximum are refused, or left blank in reports, where the
  mean or maximum is not above 0.
- Densities of flat and thick samples cannot be compared, since one is for areas and the other volumes.
- Regions of neighbourhoods are not kept in merged samples, or in samples made from some cell types.
- Region interactions leave out neighbourhoods with no others nearby, and say how many.
- Merging samples clears the region of overlapping cells that had a different one in each sample.
- Region interactions leave out region 0 unless asked.

Statistics

- "Compare channels" normalises over all of the chosen cells. MATLAB normalised each cell type by
  itself, which removed the differences being compared.
- Nearest neighbours are searched for within one sample, a cell is not its own neighbour, and expected
  values come from each sample's own mixture. If a cell may be its own neighbour, they allow for that;
  otherwise rare types look attracted to themselves.
- Ripley's clustering is two-dimensional and is compared with cells chosen at random from the same
  area. It uses one window for all cell types unless changed. MATLAB had nothing to compare with.
  There is no comparison for cell types of more than 30,000 cells, which would take too long.
  MATLAB's window could not choose the last cell type if there were at least as many types as samples.
- Dispersion uses Clark-Evans, corrected for the tissue's edges, and a corrected Eberhardt index.
- The volume of a thin section is its area times its thickness. MATLAB's outline left out 20 to 54% of the
  samples compared, so its densities were too high.
- Cross-correlation is divided by the number of rows. Confidence regions are chi-square
  ellipses, fitted to the rows being compared. MATLAB fitted them to the whole sample.
- Spearman and Kendall p-values are exact for up to 9 rows, and are labelled as approximate above that.
  MATLAB uses slightly different approximations, by up to about 1%.
- Percentages of regions are of the rows that have a region, and the tables count the others.
- Pseudospace keeps cells that are not of the chosen types, and leaves gaps where nothing was measured.
  Values are normalised without neighbourhoods that have no cells. Correlation and region statistics still
  normalise with them, as MATLAB does, so covariances of standardised values depend on how much is empty.
- Bars are not stacked if their cell types overlap, because they would add up to more than the whole.
- Areas, volumes and densities use each sample's scale, which can be set in **Samples**. MATLAB assumed
  micrometres.
- A running total is the real total. MATLAB rescaled it to fit the plot.
- Samples without a value, or without regions, are left out of prevalence correlations.
- Region statistics show the average for each cell unless "Sum" is chosen, which is what MATLAB showed.
- P-values treat each row as independent, although neighbouring rows are not. They are not corrected for
  the number of comparisons.
- The decision tree is scikit-learn's, and reports its accuracy on cells it has not seen.

Surfaces and distances

- Distance to a surface is measured to its nearest edge. MATLAB measured to its nearest corner.
- An image is placed where its file says. MATLAB always started it at 0, 0.
- A piece of a surface that is exactly the smallest size is kept. MATLAB drops it in 2D and keeps it in 3D.
- Cutting one surface with another follows both outlines exactly in 2D.
- Random cells have no values except their position. Added cells join any drawn cell types that they
  are inside.
- Two cells in the same place are 0 apart. MATLAB left out distances of 0.
- Spots typed with a Z of 0 are measured in 3D. MATLAB measured them in 2D.
- Surfaces are made for each sample separately. MATLAB pooled the samples on the plot.

Other

- t-SNE, UMAP, PHATE and the rest come from different code with different default settings, so points
  land in different places. They use at most 20,000 rows unless changed; the other rows stay blank.
  PHATE and TSCAN were written for CytoMAP, because the PHATE package's licence (GPL) does not suit
  CytoMAP's (MIT).
- PHATE's square root option works. MATLAB passed on a setting for it that had no effect.
- Locally linear embedding is always steadied. MATLAB did not do so with at least as many columns as
  neighbours, where small rounding errors can change the whole picture.
- FlowJo import uses the file that the workspace refers to, or stops and lists them if it is not in
  exactly that place and several different files have its name. MATLAB looked beside the workspace first. Samples in no group get their own.
- CSV rows with different values for the same marker stay separate cells. MATLAB could join them if some
  files did not have that marker.
- In equations, anything worked out from a blank is blank, including comparisons, and so is dividing by
  zero. MATLAB gives false and infinity. If a name means two things, add (channel), (cell type),
  (average) or (total).
- Regions are out of date once any marker, cell type, position, scale or other regions that they were found
  from changes, even if it is changed back. They keep their labels, with a warning wherever they are used,
  but cannot be used on more samples until they are found or drawn again. Adding cells does not count: new
  cells have no region.
- A cell type or channel has one name in every sample. Giving it a new one in only some of them puts the regions
  that use it out of date, after asking.
- Regions cannot be used where the same name means something else, such as a principal component of cells
  instead of neighbourhoods, or where neighbourhoods measured the space inside the tissue another way.
- Only one browser window uses CytoMAP at a time. Opening another takes over, and the first offers to take it back.
- If an analysis has just changed the samples, CytoMAP does not run or remove anything until that is on screen.
- Adding a cell type marks one cell for each row of the file. If several fit equally well, it picks one and
  says so.
- A workspace from an earlier version opens as a new one, with its cells, channels, cell types, surfaces and
  drawings. Its neighbourhoods and regions are left out, and listed, because those versions did not keep
  enough about how they were found. The file itself does not change.
- Analyses do not use neighbourhoods after the cells at their centres have changed, until they are made again.
- Principal components and similar channels cannot be compared, or merged, if separate runs made them.
- Exported neighbourhoods say whether each channel is a total or an average.
- Saving asks before replacing a file that another program, or another copy of CytoMAP, has changed.
- Large images are averaged when they are made smaller, so small bright spots fade but do not vanish.
- Removing a cell type keeps its cells. **Samples > Delete cells without a cell type** deletes them.
- Making a sample from some cell types keeps every cell type of the cells it copies.
- Figures are saved as pictures, not MATLAB `.fig` files.
- MATLAB's script for copying a channel inside one particular Imaris file was not ported.
- An analysis can be stopped between steps, but not in the middle of one, such as while t-SNE, UMAP or
  locally linear embedding is calculating.
- If an analysis fails or is stopped, the samples are left as they were.

Known limits

- Two copies of CytoMAP that save the same file in the same instant are not kept apart.
- Stopping an export leaves the files that it had already finished.
- A page from another program on this computer, opened in the same browser, is sent CytoMAP's sign-in
  cookie. Browsers share cookies between everything on one computer.

## Phase 0 results

Measured on an Apple M5 Max; slower lab machines still need testing.

`frontend/e2e/plot.mjs` repeats the plot checks.

| Check | Result |
|---|---|
| FlowJo import, 9 samples x 22 gates | Rectangle gates within 1 cell of FlowJo; gates that are, or sit inside, polygons within 2% (or 5 cells) |
| Panning 1,000,000 cells in Chrome | 60 frames per second |
| Gating 1,000,000 cells | About 0.1 s |
| Packaged macOS app | Works; 462 MB, about 4 s to start; not signed for distribution |
