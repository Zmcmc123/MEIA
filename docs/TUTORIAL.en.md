[中文](TUTORIAL.zh-CN.md) | [English](TUTORIAL.en.md)

# MEIA tutorial · From atomic structures to 2D and 3D figures

Xiaomei_974 & codex · MEIA v0.16.0

To reproduce the interface figure, download the [gas–liquid close-up workspace](../examples/gas.workspace.meia.json) and open it as described in Section 2. Section 5 shows how to keep CO₂ in full color while fading one water molecule. To start from a raw structure, use `CONTCAR` and compare the two sets of bond rules in Section 7.

## 1. Start MEIA

Open a terminal in the project root. For the first run, create a Python 3.10 environment and install the dependencies.

```bash
conda create -n meia_env python=3.10 -y
conda activate meia_env
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On subsequent runs, use these commands from the project root.

```bash
conda activate meia_env
python -m streamlit run app.py
```

Open the `Local URL` printed in the terminal, usually `http://localhost:8501`, in a browser with WebGL 2 support. Switch between 中文 and English in the upper left. Press `Ctrl+C` in the terminal to stop the server.

## 2. Import a structure or open the gas–liquid close-up

| Example file | What to try |
| --- | --- |
| [CONTCAR](../examples/CONTCAR) | Import 225 atoms with periodic boundaries in all three directions |
| [gas.workspace.meia.json](../examples/gas.workspace.meia.json) | Restore 617 atoms, the close-up, the interface surface and the depth-fade exclusions |
| [meia-visual-state.workspace.meia.json](../examples/meia-visual-state.workspace.meia.json) | Restore the 225-atom reference figure and inspect local Ca–O bonds |

**Start from a structure file.** Open **File** in the sidebar and load `examples/CONTCAR` under **Upload Structure File**. Check that the page reports 225 atoms and the legend lists H, C, O, Si and Ca. MEIA also reads other ASE-supported formats including POSCAR, CIF and XYZ.

The first structure file opens immediately. To replace an existing structure, compare the filenames and atom counts, check **I confirm replacing the currently imported structure** and click **Import Structure File**. The new structure opens with the default style and an empty selection. If you cancel or the file cannot be read, your current structure, view and selection stay intact.

**Switch between structures.** Use **File → Choose a local structure or trajectory** to open files from different folders. Under **Switch structure file**, select an entry such as `slab-a/POSCAR` or `slab-b/POSCAR` to restore your last edits. Browser uploads and external snapshots usually omit the folder. Enter its name below the menu or leave it blank for `Unspecified/filename`. Duplicate labels get a short identifier.

Confirming a structure or workspace import or switching files saves the current structure, selection, applied view and style to a `.workspace.meia.json` file. Each structure keeps its latest snapshot. Submit forms, pause playback and apply the view before switching. Measurements and unsubmitted changes are excluded. Closing or refreshing the page does not trigger a save. Download any versions you want to keep as described in Section 10.

Direct local desktop sessions show the cache directory below the menu. On macOS it defaults to `~/Library/Caches/MEIA/workspaces`. The cache contains atomic coordinates. You can clear it after closing the app. Remote sessions have separate temporary caches. In a new session, locate the original trajectory to resume playback or restore only the embedded frame.

![The three file inputs for structures, styles and workspaces beside the 3D preview of CONTCAR](images/tutorial-en/01-file-import-overview.jpg)

**Open the gas–liquid close-up.** Download the raw JSON from the GitHub file page or use the copy in `examples`.

1. Choose `gas.workspace.meia.json` under **Import Workspace Snapshot (JSON)**. The snapshot includes coordinates, so you can open it without the XYZ file. MEIA v0.16.0 can read this snapshot even if it displays a notice that v0.13.0 created it.
2. Check the source name `gamma_5L.xyz` and the count of 617 atoms. To keep your current workspace, download a snapshot first as described in Section 10.
3. Check **I confirm replacing the currently imported structure** and click **Import Workspace Snapshot**. This replaces the structure in the current session and leaves the original file on disk unchanged.
4. Look for CO₂ above the translucent surface and the water layer below. Sections 3–6 use this snapshot. The atom numbers in those sections refer to this structure only.

### Play a trajectory and extract a frame

1. Under **File**, upload [meia-water-pair.xyz](../examples/meia-water-pair.xyz). This synthetic 32-frame example demonstrates the controls. Plain XYZ uses row order for tracking, so reordering atoms of the same element cannot be detected. Use coordinates in Å.
2. In the expanded **Cell and periodicity** panel, choose **Upload CP2K .cell (matched by step)** and upload the [matching cell file](../examples/meia-water-pair.cell). Check periodic axes and apply. Duplicate or missing steps produce an error. For a fixed cell, enter three orthogonal lengths (e.g. `10 12 15`) or three lattice vectors in Å. You can also upload a reference structure or a CP2K `.inp` with a single explicit `&CELL` containing A, B, C vectors or orthogonal ABC in angstroms or bohr. Confirm the periodic axes separately. Without a cell, playback uses nonperiodic positions.
3. Measure atoms `1 4` in 3D. Their separation changes from 2.900 Å in frame 1 to 3.350 Å in frame 9. Ordinary bonds update on every frame. Enabled hydrogen bonds are computed on pause. Geometric thresholds alone cannot establish a chemical reaction. Choose **Full view** to fit the current coordinates.
4. Frame numbers and play ranges start at 1. Stride 5 advances five frames. FPS controls target playback speed. If time is available, enter a value to find the nearest frame. In the viewer use Space to play or pause, arrows to step, Shift with arrows to move ten frames, and Home or End for the range limits.
5. Pause and extract all source atoms before wrapping, replication or hiding. EXTXYZ preserves IDs, cell and periodic axes. XYZ includes only elements and positions. POSCAR requires a full cell and sorts atoms by element. Apply the view for a 2D preview with visible measurements. Refresh the 2D preview on demand. The sidebar lists the frame used for cell and species data. Refresh it after pausing to update these values.

**Other inputs.** Multi-frame PDB accepts CP2K END blocks and MODEL / ENDMDL models. EXTXYZ uses Lattice, pbc and available IDs. LAMMPS `.lammpstrj` or `.dump` text snapshots require id and metal or real length units. Supply element, enter symbols in type order, or verify suggestions from a data file's Masses section. MEIA numbers atoms from 1 in sorted ID order. Hover to see the source ID. Coordinates are relative to the box origin. The first complete triplet among x, xs, xu and xsu is used. Unwrapped input is preserved. No continuity is inferred between frames. Enter the timestep in fs or leave it at zero if unknown. CP2K time is interpreted in fs. Energy is displayed as written.

**LAMMPS type mapping.** For a local trajectory, MEIA checks nearby input files such as `input.lammps` and `in.run`. It uses literal element lists from `pair_coeff * *` or `dump_modify … element` to suggest elements by type ID. It never runs the scripts. Review the source and order, then select **Confirm elements**. If the files disagree, enter the elements or supply a data file. Browser uploads cannot read neighboring files. Select **Remember these type IDs and elements for this session** to prefill the mapping for matching IDs when no input file suggests one. Clear the checkbox and confirm to remove that default.

**Playback and graphics.** Playback targets 30 FPS by default, with real-time lighting and outlines on atoms and ordinary bonds. For large systems, select **Smooth playback** to use flat colors. Both modes update ordinary bonds, wrapping and replicas on each frame. Playback and scrubbing skip hydrogen bond calculations. Pause or release the timeline to restore any enabled surfaces and show hydrogen bonds for the current frame according to your applied **Bonds** settings. MEIA requests high-performance graphics and displays the WebGL renderer reported by the browser. The browser and operating system choose the device. File parsing and bond detection run on the CPU.

**Wrapping.** Apply the cell and periodic axes first. Wrapping and bonded-group settings take effect immediately. To keep every atom center in the primary cell along periodic directions, enable wrapping, disable bonded grouping and display one cell. With grouping enabled, individual atoms can extend beyond the boundary. Check the active mode under the player.

**Open large trajectories.** On the computer running MEIA, connect via `localhost` or `127.0.0.1`. Select **File → Choose a local structure or trajectory** and pick the file in the desktop dialog. MEIA indexes files directly on disk, including files over 200 MB. No directory setup is needed. Keep the file unchanged while browsing. Direct local sessions fetch frames in the background. The readout above the timeline shows measured FPS. When loading falls behind, playback slows to preserve the chosen stride. Distant seeks may require buffering. Surface statistics, extraction and snapshots refer to the last synchronized frame and update on pause or release. macOS uses the system dialog. Windows and Linux desktops require Tk. For remote use, upload files or ask the administrator to set `MEIA_TRAJECTORY_DIR` to a dedicated directory. Anyone with access to the app can read the listed trajectories.

**Save and resume.** Pause and apply the desired view. Below the extraction controls, expand **Save style and trajectory workspace** and select **Download trajectory workspace snapshot**. The `.workspace.meia.json` file contains the frame, applied visual settings, type mapping, cell, periodic axes, timestep and playback options. It omits the full trajectory and disk path. Select **File → Import Workspace Snapshot (JSON)**. If the source is unavailable, choose **Locate original trajectory** or upload the original file, then confirm. MEIA checks the contents even when the file has moved or been renamed. A mismatch leaves the workspace unchanged. Select **Restore the embedded frame only** to view a still without the original.

**Animated surface.** For an orthogonal or skew cell periodic along a and b, open **Gas–liquid interface surface**, check **Show surface** and click **Apply surface settings**. During normal playback and scrubbing, the player updates a simplified mesh each frame and shows **Live surface** above the timeline. A frame without a valid surface clears the mesh and displays a notice. **Smooth playback** skips surface calculation and display while playing or scrubbing. Pausing, releasing the slider and exporting still images use the selected quality.

### Analyze a structure or trajectory

Expand **Structure and trajectory analysis** below the 2D output. With the sample trajectory and cell, enter `1 4` for the O–O distance or `2 1 3` for the first H–O–H angle. Separate multiple groups with semicolons. Indices start at 1 in source order, sorted by ID for LAMMPS. Hidden atoms are included. Display replicas are excluded.

- **Range and time.** Select an inclusive frame range and stride. The default covers up to 100 frames. Extend the range for longer trajectories. Select **Calculate**, hover over the curves or download CSV. Distances and angles use file times or the product of step number and timestep, converted to ps. Incomplete times fall back to frame numbers. Minimum image uses each frame’s periodic axes for the distance or both angle arms.
- **Radial distribution function.** Choose reference and neighbor elements, radius and bins for one frame or a trajectory. Self pairs are excluded. Each frame is normalized by cell and spherical shell volumes before averaging with equal weights. The radius must fit within half the shortest periodic translation in every sampled frame. Enter a reference volume if no full cell is available. Nonperiodic edges are uncorrected. Vacuum thickness and reference volume affect interfacial results.
- **Atomic number density.** Leave the element list empty for a total or select individual elements. Slabs use equal fractional intervals with wrapping along periodic axes. The profile averages per-frame counts divided by slab volume. Position follows the cell face normal using mean cell height for variable cells. Without a full cell, Cartesian bins give atoms per Å. Set the cell and periodic axes in **Cell and periodicity**.

### Track atoms and export animations

1. In **Dynamic species and atom tracking**, select species, trail indices such as `1,4` and a camera target such as `1`. Select **Apply tracking**. Highlights update with ordinary bond connectivity independently of manual selection. Inferred charges depend on the rules. Up to 12 trails retain 2–1000 recent playback frames. Periodic jumps break lines and seeking starts a fresh path. The camera centers on the visible home image. Enter 0 to stop following. Tracking and curves are session-only.
2. Connect directly to the local MEIA instance. Pause playback and expand **Animation and keyframe export**. An empty frame list uses one pass of the current range, stride, direction and FPS. Enter `10,1,5-8` to request that order. **Play 2D preview** renders each projection on demand and may run below target FPS. The main player shows 3D motion. Both skip hydrogen bonds. Normal playback updates a simplified surface each frame. Smooth playback omits it.
3. Select 2D or 3D, format and pixel width. Select **Generate animation or sequence**, then **Download file**. The PNG ZIP names images by output sequence and source frame. MP4, WebM and GIF require `ffmpeg` on the app’s PATH, with libx264 for MP4 and libvpx-vp9 for WebM. PNG and 2D preview work without FFmpeg. Each job allows up to 20,000 frames and a 512 MiB file. Shorten the range, increase the stride or reduce the width as needed. If a browser cannot play a format, download it and open it locally.
4. For coordinates, enter `1,5-8,16` in **Batch export keyframe structures** and prepare the EXTXYZ ZIP. Frames are unique and sorted in ascending order, with up to two million atom records per batch. Structures include the applied cell and all source atoms regardless of visibility and replication.

## 3. Frame the 3D view and apply it to 2D

The 3D view shows shaded spheres with outlines. Each half of a bond takes its color from the adjacent atom. Compose the figure in the upper view, then apply that framing to the 2D preview below.

| Goal | Action in the 3D view |
| --- | --- |
| Rotate, pan and zoom | With selection mode off, drag to rotate, Shift-drag or middle-drag to pan, and scroll to zoom |
| Set a precise direction | Set **Angle Step** and use the arrows, or click `a (100)`, `b (010)` or `c (001)` |
| Inspect an interface | Click **Gas–liquid** or **Solid–liquid**. MEIA estimates the framing from the water layer and substrate. Hover over an unavailable button to see why |
| Return to the whole structure | Click **Full view**, then **Apply Current View** |

**Click Apply Current View to copy orientation, zoom and pan to 2D.** A close-up keeps the entire structure in memory. For large systems, click **Generate/Update 2D Preview** if prompted.

![Three CO₂ atoms selected in the gas–liquid close-up, with camera controls above and view and export buttons below](images/tutorial-en/02-3d-selection-and-view.jpg)

Turn on **Selection Mode**. Click an atom to toggle it or drag a rectangle to add atoms. The wheel still zooms. Yellow outlines mark the temporary selection. **Confirm Selection** sends it to **Atom Selection** in the sidebar. **Clear Temporary Selection** discards it. The yellow outlines stay out of exported figures.

### Measure distances and angles

Click **Distance** above the 3D view and pick two atoms to measure their center-to-center distance in Å. Choose **Angle** and click H, O, H on a water molecule to see the H–O–H angle in degrees and both O–H lengths. **The second atom is the vertex.** You can also enter atom numbers starting at 1, separated by spaces or commas, and click **Measure by number**.

**Minimum image** is on by default for periodic structures. For angles, each endpoint uses the image nearest to the vertex. Dashed circles mark any substituted images. Uncheck this option to measure the displayed copies you click. Number entry uses the first visible copy of each atom.

Drag to rotate or scroll to zoom without changing the result. Use **Undo** to replace the last point. After a complete measurement, the next click starts a new one. Switching tools or pressing Esc leaves completed measurements and atom selections intact.

Expand **Measurements** to review the numbered distances and angles. Uncheck a row to hide its annotation, remove individual entries or clear all. Hiding an atom makes its records temporarily unavailable. The current browser session keeps these records. Workspace snapshots omit them.

A dashed line connects each reading to the midpoint of its segment or angle arc. Record numbers appear only in the list. Use **Show distance endpoint numbers** and **Show angle atom numbers** independently in the measurement toolbar or, after exiting, under **Measurements**. A label such as `H 4` means the fourth atom in the source file is hydrogen. Measuring both O–H distances and the H–O–H angle in water shows just three atom labels. Annotated exports follow both settings.

Click **Apply Current View** to show visible measurements in the 2D preview. Thin lines and plain text show distances in teal and angles in purple. The values come from the 3D coordinates. You can apply again after toggling atom numbers or hiding, removing or clearing records, even if the camera has stayed still.

Under **Export**, check **Include visible measurement annotations in images** to include the records visible at download time in sidebar and quick downloads. This option starts off and leaves the 2D preview unchanged. The 3D export uses the current view and the 2D export uses the last applied view. To match the annotated preview, apply the view before downloading.

## 4. Adjust atom sizes, legends and palettes

Open **Atoms**. Click **Apply Atom Settings** after making changes.

- **Covalent Radii** and **Uniform Radii** each store atom sizes and bond thicknesses. Choose a mode, adjust **Global Radius Scale**, then fine-tune each element’s **Final Display Radius / Å**. Try a smaller O or H radius if the spheres obscure O–H bonds.
- The `2D · Si` and `3D · Si` swatches on the same row are independent. Keep Si blue in 3D while preserving your existing 2D palette. **3D atom brightness** changes the lighting in 3D only.
- Enable **Element legend in 3D and 2D**. The legend shares a row with the lattice directions. The axis switch is in **Unit Cell & Periodicity**.
- Use **Reset 2D palette** or **Reset 3D palette and lighting** to restore either view separately. To lighten distant atoms, use the depth control in Section 5.

![The two element palettes, 3D brightness, shared depth fade and element legend](images/tutorial-en/03-atom-settings.jpg)

## 5. Fade distant atoms, protect selected atoms and lighten one molecule

All four panels show the same enlarged region of the [gas–liquid workspace](../examples/gas.workspace.meia.json). Compare the background water in A and B, the CO₂ in B and C, then the water molecule directly below the carbon atom in C and D.

![A shows no fading, B uses 93% depth fade, C protects CO₂ atoms 261–263, and D sets water atoms 221, 222 and 502 to 30% color strength](images/tutorial-en/09-depth-fade.jpg)

**The snapshot opens at C.** To lighten just one water molecule, go straight to D. To reproduce the entire sequence, start by removing the CO₂ exclusion in A.

### Choose the atoms

Open **Atom Selection** and enter `261-263` in **Add by Atom Number**. Numbering starts at 1. Separate individual numbers with commas. You can also confirm a selection in 3D or check **Current Selection (Searchable)**. For a large structure, add or remove atoms one page at a time.

To select all water molecules, choose `H2O` under **Select by Molecule or Ion** and click **Update Selection Only**. The table shows how many groups and atoms belong to each type and how many atoms are selected. Choose `H3O+` and `NO3-` together to select both ion types. Use the three numbers in D to change just one water molecule.

Element and species choices add to the selection by default. Overlaps count once. Check **Replace current selection with the chosen elements, molecules or ions** to ignore the existing selection and atom number field. Selecting O includes oxygen in CO₂ and the substrate. **Update Selection Only** preserves colors and visibility. Use **Apply Atom Operations** at the bottom of the form to apply edits in the same step.

MEIA uses the distance rules in **Bonds** for pairs marked for periodic unwrapping. It counts each cross-boundary molecule once and ignores hydrogen bonds and repeated cells. For example, HNO₃ has one N bonded to three O atoms and one H bonded to one of those O atoms. Charge labels are inferred from connectivity and cannot establish actual charge. Unrecognized finite groups are labeled by composition only. Single atoms are listed separately. Periodic networks contribute only to the reported network atom count.

**Apply each local change in two steps.** First choose the atoms and the operation, then click **Apply Atom Operations**. Next uncheck completed operations such as **Change Absolute Color Strength**, check **Clear Selection** and click **Apply Atom Operations** again. Clearing keeps the edits and lets you judge the result without the selection itself protecting atoms from fading. Before switching targets, check the number field and clear any operations left over from the previous step.

### Reproduce the four panels

| Panel | Action | What to look for |
| --- | --- | --- |
| A | Select `261-263`. Under **Depth fade for selected atoms (2D and 3D)** choose **Remove exclusion**, apply and clear the selection. In **Atoms**, set **Depth fade (2D and 3D)** to `0%` and click **Apply Atom Settings** | Both near and distant atoms keep their original colors |
| B | Move the same slider to `93%` and click **Apply Atom Settings** | Foreground water stays vivid while distant water and CO₂ become paler |
| C | Select `261-263`, choose **Exclude from depth fade**, apply and clear the selection | CO₂ returns to full color while the background stays pale. This works with any group of atoms |
| D | Select only `221,222,502`. Leave the depth-fade choice at **Keep unchanged**. Check **Change Absolute Color Strength**, set **Target Color Strength** to `30%`, apply and clear the selection | H #221, H #222 and O #502 become paler together. CO₂ stays at full color |

![Before applying D, yellow outlines mark one water molecule. The sidebar shows 30% strength and the three excluded CO₂ atoms](images/tutorial-en/08-atom-selection.jpg)

**How do the controls interact?** Depth fade depends on camera direction and depth. Both views use the same setting. Exclusions persist after you clear the selection and also cover periodic copies and the corresponding half-bonds. Manual colors and strengths take priority. In D the target strength is `30%`, with no second fade applied. Lighter atoms still obscure objects behind them.

**How do I undo a change?** For this snapshot, set `221,222,502` back to `100%`, apply and clear the selection to return to C. If you also assigned a custom color, check **Change Per-Atom Color** and apply **Restore Inherited Element Color**. To let CO₂ fade again, remove its exclusion as in A and leave depth fade at `93%`. Turning global depth fade off preserves manual edits.

## 6. Adjust the gas–liquid surface

Click **Gas–liquid** for a closer look at the water layer. The camera controls change the framing. Use **Gas–liquid interface surface** in the sidebar to generate the surface. Use a complete orthogonal or skew cell with periodic a and b directions. MEIA shows one in-plane repeat of the upper surface. It measures height along the normal to the ab plane pointing towards +c. If c is tilted, atoms crossing the c boundary also shift laterally.

![Gas–liquid surface controls and the smooth number-density isosurface calculated from all water oxygens](images/tutorial-en/07-interface-surface.jpg)

1. Enable **Show surface**. To reproduce the example, choose **Number-density isosurface** and **All water oxygens**. Use a Gaussian width of `3.00 Å`, a number-density threshold of `0.016 Å⁻³`, a height offset of `0.00 Å` and an opacity of `0.51`.
2. Set **Surface detail (2D / 3D / SVG)** to **Editable (fewest faces)** and click **Apply surface settings**. This snapshot uses 125 water oxygens. The gas-side crossing covers 100% of the lateral grid and the simplified surface has 468 triangles.
3. To pass the surface through the outermost water oxygens, switch to **Interpolate through atoms** and **Surface water oxygens**. Start with a lateral interpolation length of `3.00 Å`. Enable **Mark participating atoms** to check the points, then turn the markers off.
4. To choose your own points, select and confirm atoms in 3D, choose **Custom atoms**, then click **Use current 3D selection**. You can also enter source atom numbers directly. Interpolation requires at least three distinct lateral positions. Choose atoms in one layer to avoid stacking two points at the same lateral position.

**If you see gaps**, check the number of participating atoms and the coverage of the gas-side crossing. Check the orientation and selection before trying a wider Gaussian or a lower density threshold. If interpolation fails, check for overlapping positions or reduce the lateral interpolation length. Increasing mesh detail cannot supply missing density crossings. These example values are specific to this visualization.

## 7. Check bonds, hydrogen bonds and local connections

Load the [225-atom reference workspace](../examples/meia-visual-state.workspace.meia.json) as in Section 2 and open **Bonds**. The table lists only element pairs with actual matches. Compare the same structure under the default style and the saved rules.

| Pair | Fresh CONTCAR import | Reference workspace | Global setting in the workspace |
| --- | ---: | ---: | --- |
| C–O | 2 | 2 | Shown, used for unwrapping |
| Ca–Ca | 23 | 23 | Hidden, excluded from unwrapping |
| Ca–O | 172 | 275 | Hidden, excluded from unwrapping |
| H–O | 35 | 35 | Shown, used for unwrapping |
| O–Si | 96 | 96 | Shown, used for unwrapping |

![Matched element pairs and the controls for bond width, outline width and outline color](images/tutorial-en/04-bond-settings.jpg)

The reference workspace increases the maximum Ca–O distance from `2.42 Å` to `3.00 Å`, so more pairs match. Visibility and periodic unwrapping have independent switches. When MEIA generates rules, it turns both off by default if the shortest matched distance exceeds `2.0 Å`. This display convention cannot establish the type or strength of a chemical bond.

- **Edit global rules.** Set the distance limits, visibility and unwrapping for a pair and click **Apply Bond Settings**. The reference uses a bond width scale of `0.45`, an outline width of `0.25` and outline color `#231815`.
- **Show only local Ca–O bonds.** In **Atom Selection**, select oxygen atoms `47,48`, set the Ca–O rule to **Force Show** and click **Apply Atom Operations**. The reference workspace already contains this change. Select **Inherit Global Setting** to undo it. You can also hide atoms or override hydrogen bond visibility for the selection.
- **Hide and restore individual images.** In 3D selection mode, pick only the copy you want to hide and confirm the selection. Under **Atom Selection**, enable visibility changes, choose **Hide Selected Atoms** and apply. Hiding the primary copy leaves the periodic image and its bond visible. After clearing the selection, find the element, number and cell offset under **Hidden atoms**, then choose **Restore selected** or **Restore all**. Colors and bond rules still apply by source number.
- **Bonds across cell boundaries.** In a static structure, **Force Show** adds the missing Ca image for a matching contact even when Ca–O unwrapping is off. Bonds can share an image, which retains its source atom number. If a bond is still missing, check the main bond switch, the distance range and any hiding rules at either endpoint. In trajectory mode, include the neighboring cell in the display range.
- **Check hydrogen bonds.** Dashed lines show 21 O–H···O contacts that meet the geometric criteria in this example. The donor O–H cutoff is fixed at `1.3 Å`. This example uses an H···O distance of at most `2.5 Å` and an angle of at least `120°`. Hiding ordinary bonds leaves donor detection unchanged.

## 8. Unwrap molecules and set periodic ranges

Reopen the gas–liquid snapshot and click **Solid–liquid** to inspect the water next to the substrate. Expand **Unit Cell & Periodicity**.

![Solid–liquid close-up with controls for unwrapping, lattice directions and the three periodic ranges](images/tutorial-en/05-cell-periodic.jpg)

1. Choose a unit cell display mode and enable **Unwrap Cross-Boundary Atoms by Bonding**. If a water molecule still appears split, check that its H–O bonds match and participate in unwrapping.
2. Enable **Show a/b/c Lattice Directions**. Red, green and blue represent a, b and c. When a positive axis points toward you, its symbol is ⊙. When it points away, its symbol is ⊗.
3. Enter the start and end along each axis. The range includes the start and excludes the end. `[0, 1)` shows one period. Set a to `[-1, 2)` to show three periods. Only the primary cell has a frame.
4. Check the estimated number of displayed atoms and click **Apply Unit Cell & Periodicity Settings**. If MEIA reports a conflict, review the listed pairs.

**If whole water molecules appear outside the cell**, enable **Wrap into Primary Cell (In Cell)**, keep **Unwrap Cross-Boundary Atoms by Bonding** on and click **Apply Unit Cell & Periodicity Settings**. Each water molecule moves with its oxygen. A hydrogen near a boundary can still extend outside. To keep every atom center inside, turn off unwrapping and use `[0, 1)` on all three axes. This can split molecules across cell faces. Wrapping affects only periodic directions. Clear the option and apply again to restore the previous display. The source file stays unchanged.

## 9. Export 3D and 2D figures

For matching compositions, click **Apply Current View** in 3D and check the 2D preview below. The 3D download uses the live camera. The 2D download uses the last applied view. The 2D preview retains a white canvas in dark mode.

![Both export targets checked, the 2D gas–liquid preview and the three quick download buttons](images/tutorial-en/06-export-and-snapshot.jpg)

1. Expand **Export**. **Export 3D** and **Export 2D** are both checked by default. Uncheck one for a single image.
2. Choose **Export Format**, **Export resolution (DPI)** and **Transparent Background**, then click **Apply Export Settings**.
3. Click **Download images**. With both views checked the example produces `gamma_5L_meia.zip`. A single view downloads directly, for example `gamma_5L_meia_2d.svg` for 2D SVG.
4. For a different format, use the PNG, SVG or PDF button below the relevant view. These buttons use the applied resolution and background settings without changing the sidebar format. If they are missing, check that the corresponding export target is enabled.

| Goal | Recommended format | What the file contains |
| --- | --- | --- |
| Preserve the on-screen 3D lighting | 3D PNG or PDF | A WebGL rendering. The PDF embeds a high-resolution image, so atoms cannot be edited individually |
| Edit atoms, bonds and surfaces in Illustrator | 2D SVG or PDF | Vector artwork. Try **Editable (fewest faces)** for the surface |
| Edit 3D atom fills | 3D SVG | Each vector fill is grouped with transparent shading and outlines. Bonds and surfaces are separate raster layers. Lighting can differ from the screen |
| Insert a 2D figure into a report | 2D PNG | A raster image at the selected DPI with optional transparency |

The long edge of a 3D figure is 8 inches, or 4,800 pixels at `600 DPI`. DPI also controls the image embedded in a 3D PDF and the raster layers in a 3D SVG. For close-ups, SVG export removes off-screen objects and trims shapes at the viewport edges.

## 10. Save your workspace or reuse a style

Apply your settings and current view first. In **Export**, enter an **Export Name** for the two JSON files. Image names still come from the structure file.

- **Download General Style Preset** saves `<name>.style.meia.json`. To reuse the palettes, sizes, bond rules and other global settings, load a different structure, use **Import General Style Preset (JSON)** and click **Apply General Style Preset**. A style omits coordinates, per-atom changes and the close-up crop.
- **Download Workspace Snapshot** saves `<name>.workspace.meia.json`. It includes the structure, applied framing, surface settings, selection, depth-fade exclusions and per-atom changes. Reopen it as in Section 2 to continue editing. The interface language and export target checkboxes stay outside the snapshot.

Before sharing a figure, reopen the snapshot and check the atom count, framing, protected atoms and interface surface. Open the actual export to confirm the legend, lattice directions, edges and background transparency.
