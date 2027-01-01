# CytoMAP

**See how cells are arranged in tissue.** Once another program has found the cells in your images,
CytoMAP uses their positions, types and marker levels to help you find areas with a similar mix of cells,
and see how those areas fit together.

![Four cell types in a made-up piece of tissue, drawn in CytoMAP](docs/images/cell-types.png)

This is an independent rewrite of [CytoMAP](https://github.com/DrStoltzfus/CytoMAP), created by Dr. Caleb
Stoltzfus and colleagues. Please report problems with this version
[here](https://github.com/tygern/CytoMAP/issues), not to the original authors.

> **New version in testing.** CytoMAP has been rewritten from MATLAB to Python and React. Its results
> have not yet been compared with the MATLAB version on real studies; see
> [what is different](docs/rewrite-plan.md#differences-from-matlab). The MATLAB version is in
> [`legacy/`](legacy) and is described [below](#matlab-version).

## How it works

![Moving diagram: a circle visits places in the tissue and works out the mix of cells in each, then places with a similar mix become a region](docs/images/how-it-works.svg)

| Find regions | See which regions touch |
| --- | --- |
| [![The same tissue, coloured by five regions](docs/images/regions.png)](docs/images/regions.png) | [![A table and a network of the borders between regions](docs/images/interactions.png)](docs/images/interactions.png) |

You can also:

- **Explore** cells in 2D or 3D, and draw around them to make new cell types
- **Compare** samples and groups with heatmaps, box plots and correlations
- **Measure** distances between cells, and from cells to surfaces you make around tissue or regions
- **Check** whether cells cluster together, with Ripley's clustering and nearest neighbours
- **Export** pictures, and tables for CSV or Prism

<sub>The pictures show made-up cells, not a real study. The diagram is simplified.</sub>

## Installing

Download the installer for your computer from the releases page:

- **Mac** (Apple silicon, macOS 15 or later):
  [`CytoMAP-macOS.dmg`](https://github.com/tygern/CytoMAP/releases/latest/download/CytoMAP-macOS.dmg). Follow
  [these steps](docs/first-open-macos.txt) the first time you open it.
- **Windows** (64-bit): `CytoMAP-Windows-Setup.exe`. Windows may say it protected your PC, because the
  installer is not signed. Choose **More info**, then **Run anyway**.

CytoMAP opens in your web browser, but everything stays on your computer. A small window shows that it
is running. Use that window to open CytoMAP again or to quit it. If you open it in a second browser window or
tab, the first one stops until you choose **Use it here**.

## Getting started

1. Choose **Open…** and pick a `.cytomap` workspace, a FlowJo `.wsp` file, or a folder of `.csv`
   files. A folder is one sample, with one file per cell type. To import several samples at once,
   choose the folder that contains their folders.
2. Look at the cells in **Plot 1**. **Draw outline** and **Draw rectangle** make new cell types.
3. Choose **Neighbourhoods and regions › Make neighbourhoods**, then **Find regions or clusters**.
4. Use the other menus to compare regions, measure distances and export results.
5. Choose **Save…** to keep everything in one `.cytomap` file.

You can also [add your own analyses](docs/extensions.md).

## Running from source

Requires [uv](https://docs.astral.sh/uv/) and Node.js.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
uv run --project backend cytomap      # or give it a file or folder, or --demo 100000
```

Checks:

```sh
cd backend && uv run ruff check && uv run mypy && uv run pytest
npm --prefix frontend run lint && npm --prefix frontend test
node frontend/e2e/workflow.mjs             # import, gate, analyse, save and reopen in Chrome
node frontend/e2e/explore.mjs              # every part of the plot
node frontend/e2e/truth.mjs                # plots show what the data says, and work is not lost
node frontend/e2e/known-answers.mjs        # the main calculations through the page, against answers worked out separately
node frontend/e2e/plot.mjs                 # speed with 1,000,000 cells
node frontend/e2e/analyses.mjs             # run every analysis from its form
```

`pytest` also compares the results with answers that the original CytoMAP gave in MATLAB for made-up tissue. See
[matlab-check](matlab-check/README.md).

To remake the screenshots above after changing the interface, run `node frontend/e2e/pictures.mjs`.

After changing the API, run `npm --prefix frontend run types`.

To build the app, run these from `backend/`:

```sh
uv run --group package pyinstaller packaging/cytomap.spec
packaging/macos.sh                       # disk image, on a Mac
iscc /DAppVersion=2.0 packaging\windows.iss   # installer, on Windows with Inno Setup
```

The **Installers** workflow on GitHub does this for both. Pushing a tag such as `v2.0.0` also drafts a
release. Set `CYTOMAP_APP` to a packaged app to run the browser checks against it.

## MATLAB version

Histo-Cytometric Multidimensional Analysis Pipeline (CytoMAP) 

[![Image.sc forum](https://img.shields.io/badge/dynamic/json.svg?label=forum&amp;url=https%3A%2F%2Fforum.image.sc%2Ftags%2Fcytomap.json&amp;query=%24.topic_list.tags.0.topic_count&amp;colorB=brightgreen&amp;&amp;suffix=%20topics&amp;logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAA4AAAAOCAYAAAAfSC3RAAABPklEQVR42m3SyyqFURTA8Y2BER0TDyExZ+aSPIKUlPIITFzKeQWXwhBlQrmFgUzMMFLKZeguBu5y+//17dP3nc5vuPdee6299gohUYYaDGOyyACq4JmQVoFujOMR77hNfOAGM+hBOQqB9TjHD36xhAa04RCuuXeKOvwHVWIKL9jCK2bRiV284QgL8MwEjAneeo9VNOEaBhzALGtoRy02cIcWhE34jj5YxgW+E5Z4iTPkMYpPLCNY3hdOYEfNbKYdmNngZ1jyEzw7h7AIb3fRTQ95OAZ6yQpGYHMMtOTgouktYwxuXsHgWLLl+4x++Kx1FJrjLTagA77bTPvYgw1rRqY56e+w7GNYsqX6JfPwi7aR+Y5SA+BXtKIRfkfJAYgj14tpOF6+I46c4/cAM3UhM3JxyKsxiOIhH0IO6SH/A1Kb1WBeUjbkAAAAAElFTkSuQmCC)](https://forum.image.sc/tags/cytomap)
[![Github All Releases](https://img.shields.io/github/downloads/DrStoltzfus/CytoMAP/total.svg)](https://github.com/DrStoltzfus/CytoMAP/releases/tag/1.4.22)


## Introduction 

This program is meant to make advanced data analytic techniques
accessible for Histo-Cytometry data. The goal is to take established
analytical techniques, such as neural network based clustering
algorithms, and package them in a user friendly way, allowing researchers
to use them to explore complex datasets. For an in depth walkthrough, [check out the wiki.]( https://gitlab.com/gernerlab/cytomap/wikis/Home )

Authored by: 

Dr. Caleb Stoltzfus - Lead Author

Yajun Wu (Cherie)- Technical Assistant, September 2019 to June 2020, *University of Washington, Mechanical Engineering*

Jakub Filipek - Technical Assistant, October 2018 to August 2019, *University of Washington, Paul G. Allen School of Computer Science and Engineering*

## Citation

If you use CytoMAP please cite our Cell Reports paper:

**Stoltzfus, C. R., Filipek, J., Gern, B. H., Olin, B. E., Leal, J. M.,  Wu, Y., ... & Gerner, M. Y. (2020). CytoMAP: a spatial analysis  toolbox reveals features of myeloid cell organization in lymphoid  tissues. *Cell reports*, *31*(3), 107523.**

## Install 
You can download the necessary MATLAB files to run [CytoMAP here](https://gitlab.com/gernerlab/cytomap/-/archive/master/cytomap-master.zip?path=CytoMAP) 

To run CytoMAP in MATLAB you will also need to install MATLAB 2018b or later and the following toolboxes:
* Optimization Toolbox
* Deep Learning Toolbox
* Image Processing Toolbox
* Statistics and Machine Learning Toolbox
* Bioinformatics Toolbox

You can download an installer for the compiled version of [CytoMAP here](https://github.com/DrStoltzfus/CytoMAP/raw/main/StandaloneInstaller/CytoMAP_Installer_WindowsV1.4.21.exe)

For the compiled version there is less built in functionality in the figure window. However, you do not need to install a full version of MATLAB.

## Input:

### .csv files:

Any dataset structured as a .csv, with at least x-y positional data can be loaded into this program. The data should be formatted as Columns of parameters and rows of individual cells/objects. Individual .csv files will be treated as separate phenotypes. For best results when loading multiple phenotypes, each csv(phenotype) should have the same markers/channels and the first row of all csv files should have the same channel names in the same order. 

#### Example:
> If you use the 'load csv' function and select four .csv files, each containing columns of channel intensities 
> and rows of individual cell objects, CytoMAP will create one new sample with four cell types. The names of the cells will be the names of the .csv files. The name of the sample will be the common string among the four .csv file names.

### .wsp+.fcs files:

Under limited conditions .wsp files, with associated .fcs files can be directly uploaded.
* There must be at least two positional channels, i.e. X,Y, and/or Z.
* There can not be any ellipse or histogram gates.
* Some of the more advanced components of .wsp, like compensation matrices and derived parameters are supported, though not thoroughly tested and can break things.

### .mat Previous workspace files:
You can save a workspace as a .mat file, which can be loaded later. 
When saving a workspace, all data, neighborhoods, and trained clustering 
networks are saved. Any open figures are not saved.

> Always check your data after uploading to confirm everything worked properly.

## Troubleshooting

If you run into bugs, or have questions about features; post a question on the [Scientific Community Image Forum.](https://forum.image.sc/) Be sure to add the *cytomap* tag to your topic for visibility.

**Have fun exploring your data!**# CytoMAP
