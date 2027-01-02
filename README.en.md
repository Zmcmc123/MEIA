[中文](README.md) | [English](README.en.md)

# MEIA v0.16.0

**Molecular and Extended-system Illustration Assistant**

Xiaomei_974 & codex & GLM 5.4

MEIA is an atomistic-structure visualization application for interactive inspection and publication-oriented 2D/3D illustration. It uses ASE for structure I/O and Streamlit, WebGL 2, and Matplotlib for interaction, rendering, and export.

> MEIA is under active development. It does not replace professional atomistic modelling software or guarantee physical correctness.

[![MEIA 2D visualization feature overview](docs/images/readme/MEIA-feature-overview.en.png)](docs/images/readme/MEIA-feature-overview.en.svg)

## Features

- **Import structures** from POSCAR, CONTCAR, CIF, XYZ, LAMMPS data and other formats.
- **Switch structures** by folder and filename in **File**. MEIA saves the applied workspace before switching and keeps the latest snapshot for each structure.
- **Play MD trajectories** from CP2K XYZ, EXTXYZ, PDB or LAMMPS text dumps. Track atoms, measure and extract one frame. Try the [synthetic water pair](examples/meia-water-pair.xyz) with its [cell file](examples/meia-water-pair.cell).
- **Analyze trajectories** with distance, angle, RDF and density plots. Select species dynamically, draw trails and follow atoms. Direct local sessions support 2D and 3D PNG sequences plus MP4, WebM and GIF with FFmpeg. See the [tutorial](docs/TUTORIAL.en.md).
- **Frame a view** in 3D and apply the same rotation, zoom and pan to 2D.
- **Style the model** with separate 2D and 3D palettes, adjustable atom sizes, bonds, hydrogen bonds and unit cells.
- **Highlight selected atoms** by changing their color, hiding neighbors or excluding them from depth fade.
- **Inspect interfaces** in orthogonal or skewed cells with a gas–liquid surface and close-ups of the gas–liquid and solid–liquid regions.
- **Export figures** as PNG, SVG or PDF. Save a workspace or reuse a style for batch rendering.

## Download the project without Git

1. On the GitHub repository page, click the green **Code** button and select **Download ZIP**.
2. Extract the archive; the project folder is normally named `MEIA-main`.
3. Open that folder in a terminal (Anaconda Prompt on Windows) and confirm that it contains `app.py` and `requirements.txt`.

## Requirements

- Python 3.10 (verified with 3.10.19).
- Python dependencies listed in [`requirements.txt`](requirements.txt).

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

Start with [CONTCAR](examples/CONTCAR) to practice importing a structure, or load the [gas–liquid close-up workspace](examples/gas.workspace.meia.json) to explore the interface surface, depth fade and 2D/3D export.

- [English Tutorial](docs/TUTORIAL.en.md)
- [中文教程](docs/TUTORIAL.zh-CN.md)

If GitHub shows only image placeholders, the current network is usually unable to reach GitHub's raw-image domain; download the ZIP and open the files under `docs/images/` locally.

Batch-rendering options:

```bash
python -m meia.batch --help
```

The input may be a directory or a single structure file. `--preset` cannot be combined with the rendering options, and `--lang` (or the `MEIA_LANG` environment variable) selects Chinese or English help. Exit codes: `0` all files rendered, `1` at least one file failed, `2` invalid arguments or no structure files found. Without `-o`, images are written next to the structure files; `--no-axes` omits the lattice-direction indicator.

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
