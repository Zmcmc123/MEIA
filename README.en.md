[中文](README.md) | [English](README.en.md)

# MEIA

**Molecular and Extended-system Illustration Assistant**

Xiaomei_974 & codex & GLM 5.4

MEIA is an atomistic-structure visualization application for interactive inspection and publication-oriented 2D/3D illustration. It uses ASE for structure I/O and Streamlit, WebGL 2, and Matplotlib for interaction, rendering, and export.

> MEIA is under active development. It does not replace professional atomistic modelling software or guarantee physical correctness.

[![MEIA 2D visualization feature overview](docs/images/readme/MEIA-feature-overview.en.png)](docs/images/readme/MEIA-feature-overview.en.svg)

## Features

- Read POSCAR/CONTCAR, CIF, XYZ, LAMMPS data, and other formats supported by ASE.
- Rotate, pan, zoom, and select atoms in 3D, then hide or show certain atoms or chemical bonds.
- Use covalent- or uniform-radius profiles and configure colours, bonds, hydrogen bonds, the unit cell, and periodic replicas.
- Drag to rotate the shaded ball-and-stick model, Shift-drag to pan and scroll to zoom. Apply the view to sync orientation, zoom and pan with the 2D preview and export. Apply the full view to restore automatic framing. Workspace snapshots save the applied viewport.
- Edit 2D and 3D element colors side by side in the atom settings. Brightness affects 3D only. A single slider controls depth fade in both views. Set it to 0% to turn fading off. Per-atom color overrides and reduced strengths bypass depth fade on the atom and its half-bonds.
- Confirm a selection in 3D or specify atoms in the sidebar. Choose “Exclude from depth fade” under “Depth fade for selected atoms (2D and 3D)” and click “Apply Atom Operations”. The exclusion covers periodic copies and half-bonds, survives clearing the selection and is saved in workspace snapshots. Re-select the atoms and apply “Remove exclusion” to undo it.
- The 2D preview uses a white canvas in both themes. Exported images retain the chosen background transparency.
- The element legend shares a row with the a/b/c lattice indicator. Toggle them separately in the atom and unit cell settings. Red, green and blue indicate a, b and c. For an axis seen end-on, ⊙ means the positive direction points toward the viewer and ⊗ means it points away.
- Axis letters and element symbols use Arial Bold in 2D and 3D. If Arial is unavailable, the preferred fallbacks are Liberation Sans Bold and DejaVu Sans Bold.
- Generate large-system 2D previews on demand, with paged atom selection and interaction-only layer simplification.
- Import and export style presets and workspace snapshots, or batch-render multiple structures.
- Full view fits the structure. Gas–liquid and solid–liquid close-ups use estimated water and substrate heights along c in orthogonal cells. These controls only change framing.
- Choose PNG, SVG or PDF and apply the export settings. **Download images** saves both views in a ZIP by default, or a single image if only one view is checked. Shortcuts below each view download individual files without changing the sidebar format.
- 3D uses the live camera and 2D uses the applied camera. PNG and the WebGL image embedded in the 3D PDF use the chosen DPI. The long 3D edge is 8 inches. The 2D SVG and PDF keep vector graphics. In 3D SVG each atom groups its editable vector fill with transparent highlights, shadows and outlines. Bonds and surfaces are separate bitmap layers. Axes and legends remain editable. All bitmap layers use the chosen DPI. Choose PDF or PNG for the closest match to the displayed lighting. Zoomed SVGs remove offscreen geometry and trim paths crossing the viewport.

The gas–liquid interface panel can render a number-density isosurface or interpolate through selected atoms. Both modes support 3D preview and projected figure export.

The 2D and 3D views and all exports share the selected mesh detail. Choose Editable for fewer SVG paths in Illustrator, Fine for more detail or Original for the full mesh.

In the atom selection panel, select elements to extend the current selection or check the replacement option to select just those elements. Apply the atom operations to update the selection. To use these atoms for the interface, choose custom atoms and copy the current 3D selection.

## Download the project without Git

1. On the GitHub repository page, click the green **Code** button and select **Download ZIP**.
2. Extract the archive; the project folder is normally named `MEIA-main`.
3. Open that folder in a terminal (Anaconda Prompt on Windows) and confirm that it contains `app.py` and `requirements.txt`.

## Requirements

- Python 3.10 (verified with 3.10.19).
- Python dependencies listed in [`requirements.txt`](requirements.txt).
- Node.js is not required for normal use; rebuilding the 3D frontend requires Node.js 18+ and npm.

## First-time environment setup

### If Conda is not installed

Install the version of **Miniconda** for your operating system using the [official guide](https://docs.conda.io/miniconda.html). On macOS, choose Apple Silicon (`arm64`) or Intel (`x86_64`) as appropriate. Reopen the terminal after installation and verify:

```bash
conda --version
```

A version number confirms that Conda is available.

### Create an isolated MEIA environment

Run from the project root:

```bash
conda create -n meia_env python=3.10 -y
conda activate meia_env
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This creates the `meia_env` environment and installs MEIA's dependencies. If a suitable Python 3.10 environment already exists, activate it and run `python -m pip install -r requirements.txt` instead.

## Start MEIA

From the project root, run:

```bash
conda activate meia_env
python -m streamlit run app.py
```

Streamlit normally opens a browser automatically; otherwise visit [http://localhost:8501](http://localhost:8501). Press `Ctrl+C` to stop the application.

Complete walkthroughs from importing the example `CONTCAR` to exporting SVG and a workspace snapshot:

- [English Tutorial](docs/TUTORIAL.en.md)
- [中文教程](docs/TUTORIAL.zh-CN.md)

If GitHub shows only image placeholders, the current network is usually unable to reach GitHub's raw-image domain; download the ZIP and open the files under `docs/images/` locally.

Batch-rendering options:

```bash
python -m meia.batch --help
```

The input may be a directory or a single structure file. `--preset` cannot be combined with the rendering options, and `--lang` (or the `MEIA_LANG` environment variable) selects Chinese or English help. Exit codes: `0` all files rendered, `1` at least one file failed, `2` invalid arguments or no structure files found. Without `-o`, images are written next to the structure files; `--no-axes` omits the lattice-direction indicator.

## Optional: develop the 3D frontend

After changing the interactive 3D component, run:

```bash
cd meia/components/atom_viewer/frontend
npm ci
npm test
npm run build
```

## Verification

```bash
python -m compileall -q app.py meia tests
python -m pytest -W error::FutureWarning --strict-markers -q
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the code layout, [`CHANGELOG.md`](CHANGELOG.md) for changes, and [`docs/SPEC.md`](docs/SPEC.md) for the historical requirements and decisions.

## License

MEIA is source-available software provided under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE.md) (SPDX: `LicenseRef-MITNC-1.0`):

- Anyone may use, modify, distribute, and sell the software, including for commercial purposes, without a separate license; copies must keep the copyright and permission notices.
- Anthropic, PBC, its affiliates, personnel acting on its behalf, and the models, products, and crawlers it operates (including Claude) are not granted any rights.

Third-party dependencies and bundled frontend code remain under their respective licenses; see [`license/THIRD_PARTY_NOTICES.md`](license/THIRD_PARTY_NOTICES.md).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for bug reports and feature requests, and use the private process in [`SECURITY.md`](SECURITY.md) for vulnerabilities. Unsolicited code pull requests are not currently accepted.

Copyright 2026 Xiaomei_974
