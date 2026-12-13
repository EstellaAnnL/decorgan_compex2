# DECOR-GAN for building façades (CompEx2)

This repository adapts **DECOR-GAN** to 3D façade articulation. The network takes a plain building mass and
adds balconies, loggias and a roof feature in the style of example buildings. The building mass itself is
left unchanged. Each result is then checked for how much direct sun reaches the windows and outdoor spaces,
compared with the plain building.

It is built on the original DECOR-GAN code by Zhiqin Chen et al.
([paper](https://arxiv.org/abs/2012.09159), [original code](https://github.com/czq142857/DECOR-GAN), commit `3d736bf`,
MIT licence in `LICENSE`). The original README is kept as [`README_original.md`](README_original.md). Its sister
repository, [decollage_compex2](https://github.com/EstellaAnnL/decollage_compex2), does the same with DECOLLAGE.

![The five variants of one building](docs/images/variants.png)

*One building (B001) in its five variants. `flat` is what the network receives. The other four are drawn by
rules and serve as training styles and as targets. Every building has the same mass, and only the façade and
roof change.*

---

## Contents

1. [The idea in three pictures](#the-idea-in-three-pictures)
2. [Quick start](#quick-start)
3. [Folder structure: what each file does](#folder-structure-what-each-file-does)
4. [What you get to look at](#what-you-get-to-look-at)
5. [Changes to the original DECOR-GAN code](#changes-to-the-original-decor-gan-code)
6. [Requirements and limits](#requirements-and-limits)

---

## The idea in three pictures

**1. One mass, many styles.** All 14 buildings share one mass: 9.6 m × 7.2 m, 4 storeys of 2.8 m. A
building's *style* is its façade (balconies or loggias, 1.2 / 1.4 / 1.6 m deep) together with its roof (none,
a parapet, or a canopy):

![Roof types](docs/images/roofs.png)

**2. Edits only inside the edit zones.** The network may change only three boxes: façade zone A, façade
zone B, and the roof zone (the band above the roof). Everywhere else, the output is replaced with the input
mass, so the building never grows, shrinks or moves.

![Edit zones](docs/images/zones.png)

**3. Judged by sun.** Every result is measured: hours of direct sun on the windows (March, June,
December), outdoor balcony area and its sun, and how far the output strayed outside the zones. Each
result is compared with the flat building ("Before") and the rule-drawn design ("Designed target").

| Training data | Network | Result | Measured |
|---|---|---|---|
| 20 styles (balcony / loggia + roof of 10 buildings), 10 flat buildings | DECOR-GAN, 32³ → 128³ (0.4 m → 0.1 m cells) | the flat building with balconies, loggias and a roof feature, mass unchanged | sun on windows and outdoor space, area, mass changes |

---

## Quick start

Everything runs from this folder through a single script, `facade/run.sh`. Each step prints the original
DECOR-GAN command it runs, saves a log, and opens a summary page in the browser.

```bash
bash facade/run.sh setup              # once: .venv with the packages, builds the original cutils helper
bash facade/run.sh data               # make the 70 façade cases and export them in DECOR-GAN's data format
bash facade/run.sh show B006_mixAB    # look at one case in 3D
bash facade/run.sh check              # 2-epoch trial run: is everything wired?
bash facade/run.sh train              # the original training (20 epochs on the CPU, about 2 h)
bash facade/run.sh test               # the original --prepvox on the 2 held-out buildings
bash facade/run.sh ui                 # the original interactive window: hover over the style map
bash facade/run.sh evaluate           # measure every output, 3D viewers, performance page, checks
```

Step-by-step details, file formats and the time each step takes are in **[`facade/FACADE.md`](facade/FACADE.md)**.

---

## Folder structure: what each file does

```
decorgan_compex2/
│
├── README.md                  this page
├── README_original.md         the original DECOR-GAN README (method, citation, ShapeNet commands)
├── LICENSE                    original MIT licence
├── teaser.png                 original teaser image
│
│   ── the original DECOR-GAN code ───────────────────────────────────────────
├── main.py              (*)   command-line entry: --train, --prepvox, --ui, ... ; picks the model
├── modelAE.py           (*)   the model: data loading, training loop, test (--prepvox) and the --ui window
├── modelAE_GD.py              generator and discriminator networks
├── utils.py                   voxel helpers, marching cubes, mesh writing
├── binvox_rw.py, binvox_rw_faster.py   read / write .binvox voxel files
├── cutils.pyx, setup.py       small Cython helper (built by `run.sh setup`)
├── evalAE.py, evalFID.py, evalResNet.py   the original evaluation scripts (ShapeNet metrics)
├── data_preparation/          the original ShapeNet preprocessing scripts
├── splits/                    lists of shapes; run.sh data adds the facade lists
├── data/  checkpoint/         filled by `data` and `train` (not in git)
│
│   ── everything added for façades ──────────────────────────────────────────
├── docs/images/               the pictures on this page (made by facade/toolkit/make_readme_images.py)
└── facade/
    ├── FACADE.md              the full guide: steps, data format, changes, checks
    ├── run.sh                 the one script you run (setup / data / show / check / train / test / ui / evaluate)
    ├── facade.py              the commands behind run.sh (generate, export, ingest, evaluate, preview, validate)
    ├── requirements.txt       pinned packages for .venv (torch 2.8.0, numpy 1.23.5, opencv, ...)
    ├── examples/              my_building.json: put in your own building geometry
    ├── notebooks/             every .py file as a Jupyter notebook, one cell per function, with notes (reading only)
    └── toolkit/
        ├── facade_data.py         exports cases to DECOR-GAN's layout: data/facade/*.binvox + splits/*.txt
        ├── make_notebooks.py      writes facade/notebooks/
        ├── make_readme_images.py  draws docs/images/
        ├── binvox_np.py           fast binvox reading / writing with numpy
        ├── browser_check.js       paste into a viewer page's console: checks the 3D view against its data
        └── compex2/               the façade toolkit (pure Python, no packages needed)
            ├── config.py          every fixed number: 0.1 m grid, the one mass, balcony depths, roof sizes, sun dates
            ├── generator.py       draws one building: mass, zones A/B, balconies, loggias, parapet or canopy
            ├── dataset.py         samples the 14 buildings and splits them train / dev / acceptance
            ├── caseformat.py      the case format: case.json + gzip grids (target, flat, edit_mask, zones, semantic)
            ├── grid.py            binary voxel grids (stdlib only)
            ├── transform.py       case frame ↔ model frame (axes, crop, the 0.8 m lift)
            ├── ingest.py          reads a model output back onto its case and composites it with the mass
            ├── metrics.py         measurements: area, depth, spill outside zones, sun on windows / outdoor space
            ├── solar.py           sun positions and voxel ray marching for direct sun
            ├── performance.py     writes results/performance.html (before vs designed vs model)
            ├── viewer.py          offline 3D viewer page per result + the results index
            ├── explorer.py        interactive 3D explorer of one case (used by `show`)
            ├── show.py            opens the explorer for a case, building or your own JSON
            ├── mesh.py            turns voxels into merged faces for the viewers
            ├── pipeline.py        rule-drawn ("procedural") candidates and the results index
            ├── preview.py         the summary page each step opens (facade/preview/<step>.html)
            ├── trace.py           shows how DECOR-GAN's mask covers each edit zone
            └── validate.py        all automatic checks → facade/validation/report.md
```

`(*)` = an original file with marked changes (see below). Every other original file is byte-identical
to the original code, and `evaluate` checks this.

Folders created by the steps (not in git): `.venv/`, `data/facade/`, `checkpoint/`, `samples/`,
`output_for_eval/`, and inside `facade/`: `cases/`, `results/`, `preview/`, `traces/`, `logs/`, `validation/`.

---

## What you get to look at

**3D viewer for every result** (`facade/results/index.html`): the flat input, the target, the raw network
output and the composited output side by side. Drag to rotate, with buttons for front, oblique and section
views. Added cells are shown in teal and removed cells in coral.

![3D result viewer](docs/images/viewer.jpg)

**Performance page** (`facade/results/performance.html`): one table per building. Changes against
"Before" are green when better and red when worse. A sentence in plain words sums up each row, e.g. *"cuts
summer sun on the windows more than winter sun (good shading); adds 31 m² of outdoor space"*.

![Performance page](docs/images/performance.jpg)

**Interactive style window** (`bash facade/run.sh ui`, after training): the original DECOR-GAN GUI, as in
the [GUI demo video](https://youtu.be/xIQ0aslpn8g). The output building is on the left (drag to rotate), and
the map of the 20 training styles on the right. **Hover** over the map to restyle the building as you move:
on a style picture you get that style, and between pictures a blend of the three nearest. The buildings to
restyle are listed at the bottom left.

**Step pages** (`facade/preview/<step>.html`): each step opens a short page saying what was made and what
to check. The `train` page explains how to read the sample images.

---

## Changes to the original DECOR-GAN code

Only `main.py` and `modelAE.py` are changed. Each change is marked `# FACADE:` in the code.

| Where | What | Why |
|---|---|---|
| `main.py` | `PYTORCH_ENABLE_MPS_FALLBACK=1` | lets the Apple-silicon GPU fall back to the CPU for `max_pool3d` |
| `modelAE.py` device | uses `mps` when there is no CUDA, unless `FACADE_DEVICE=cpu` (training defaults to CPU) | the original knows only CUDA or CPU; MPS runs out of memory when each building has a different shape |
| `modelAE.py` content loading | the crop and the generator mask also cover the case's `edit_region.binvox` | the original mask reaches only 0.4 m past the wall, too short for a 1.6 m balcony |
| `modelAE.py` `facade_keep_mass` | outside the edit zones the output is the input building | the mass must not change; only façade and roof are styled |
| `modelAE.py` `launch_ui` | hover updates the output, results are cached, views redraw only when they change | without this the window did not respond on this Mac |

The full table, with measurements, is in [`facade/FACADE.md`](facade/FACADE.md#changes-to-the-original-code).

---

## Requirements and limits

- **Tested on:** macOS on Apple silicon (16 GB), with the system Python 3.9. `run.sh setup` creates
  `.venv` with torch 2.8.0. Training runs on the CPU; 20 epochs took about 2 hours here. The
  `ui` window uses the Apple GPU.
- **The sun numbers measure solar access, not comfort.** They come from sun rays on a voxel model at
  latitude 40°, with no rooms, glass or weather and no surrounding buildings. Interior daylight and thermal
  comfort need a dedicated tool (for example Radiance or EnergyPlus) run on these geometries.
- **The data is synthetic:** 14 rule-drawn buildings of one mass. Real buildings go in through
  `facade/examples/my_building.json`.

## Credits

DECOR-GAN: Zhiqin Chen, Vladimir G. Kim, Matthew Fisher, Noam Aigerman, Hao Zhang, Siddhartha Chaudhuri.
*DECOR-GAN: 3D Shape Detailization by Conditional Refinement*, CVPR 2021. See
[`README_original.md`](README_original.md) for the citation.
