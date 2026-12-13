# DECOR-GAN on building façades

This folder is the original DECOR-GAN repository
(https://github.com/czq142857/DECOR-GAN, commit `3d736bf`, MIT licence, `LICENSE` unchanged)
with three additions: façade data in the original data layout, two marked changes to the original
code, and a `facade/` folder holding everything else. The original README, kept as `README_original.md`, describes the
original method and its commands.

## Workflow

Open this folder (`decorgan_compex2/`) in VS Code and use its terminal. Every step runs from here:

| Step | Command | What it does | Where to look |
|---|---|---|---|
| 1 | `bash facade/run.sh setup` | creates `.venv` and installs `facade/requirements.txt`, then runs the original `python setup.py build_ext --inplace` (builds `cutils`). Run once. | `facade/preview/setup.html` |
| 2 | `bash facade/run.sh data` | generates the 14 buildings × 5 variants into `facade/cases/` (all with **one identical mass**; see "The dataset" below), then exports them to `data/facade/` and `splits/` | `facade/preview/data.html` |
| 3 | `bash facade/run.sh show B006_mixAB` | opens a case in an interactive 3D window (also a building id, `B006`, or `facade/examples/my_building.json`) | the window |
| 4 | `bash facade/run.sh check` | 2-epoch training on 2 buildings × 4 styles. Checks that the losses are finite and a checkpoint is saved. | `facade/preview/check.html`, `samples/check/` |
| 5 | `bash facade/run.sh train` | the original training command (`EPOCHS=20` by default) | `facade/preview/train.html`, `checkpoint/style_facade_20_ae/`, `samples/train/` |
| 6 | `bash facade/run.sh test` | the original `--prepvox` on the two held-out buildings | `output_for_eval/` |
| 6b | `bash facade/run.sh ui` | the original `--ui` window, the one in the [GUI demo video](https://youtu.be/xIQ0aslpn8g): the output in 3D on the left (drag to rotate), a map of the 20 training styles on the right (**hover** to preview: on a style picture that style, between pictures a blend of the 3 nearest), and the buildings at the bottom left (click one). Press space to quit. Runs on the Apple GPU (`DEVICE=cpu` to change). | the window; `samples/ui/latent_gz.png` is the style map |
| 7 | `bash facade/run.sh evaluate` | maps every output back onto its façade case, composites it, measures it, writes 3D viewers and runs the checks | **`facade/results/performance.html`** (sun on windows and outdoor space: before vs designed vs model), `facade/results/index.html`, `facade/validation/report.md`, `facade/preview/evaluate.html` |
| – | `bash facade/run.sh notebooks` | rewrites `facade/notebooks/`: every `.py` file as a notebook, one cell per function or method with a note on what it does. For reading only; the program runs from the `.py` files. | `facade/notebooks/README.md` |

Training and testing run on the CPU by default (see the device row under "Changes to the original code"). Each step prints the exact command it runs, saves its log to `facade/logs/<step>.log`, and opens a
summary page (`PREVIEW_OPEN=0` only prints). `bash facade/run.sh preview <step>` shows that page again.

Steps 5 and 6 run the original commands. You can also type them yourself:

```bash
.venv/bin/python main.py --data_style style_facade_20 --data_content content_facade_train --data_dir ./data/facade/ --alpha 0.5 --beta 10.0 --input_size 32 --output_size 128 --asymmetry --train --epoch 20 --sample_dir samples/train
```
```bash
.venv/bin/python main.py --data_style style_facade_20 --data_content content_facade_test --data_dir ./data/facade/ --input_size 32 --output_size 128 --asymmetry --prepvox
```

## Folder layout

```
decorgan_compex2/
├── README.md                                          this project's README (folder map, pictures)
├── docs/images/                                       the README pictures (facade/toolkit/make_readme_images.py)
├── LICENSE  README_original.md  teaser.png          original, unchanged (README renamed)
├── main.py *  modelAE.py *  modelAE_GD.py  utils.py   original (* = marked FACADE changes, below)
├── binvox_rw.py  binvox_rw_faster.py  cutils.pyx  setup.py
├── evalAE.py  evalFID.py  evalResNet.py
├── data_preparation/                                 original ShapeNet scripts, unchanged
├── splits/                                           original lists + facade lists (made by step 2)
├── data/facade/<shape>/model_depth_fusion.binvox     façade shapes (made by step 2)
├── checkpoint/   samples/   output_for_eval/         original output places (steps 4-6)
└── facade/
    ├── FACADE.md    this file
    ├── run.sh  facade.py  requirements.txt
    ├── toolkit/     case generator, exporter, ingest, metrics, solar, 3D explorer, validation
    ├── examples/    my_building.json: your own geometry
    └── cases/  results/  validation/  preview/  traces/  logs/  custom/  returned/   (made by the steps)
```

## The dataset: one mass, styles are façade + roof

Every building has the same mass: 9.6 m wide, 7.2 m deep, 4 storeys of 2.8 m (`MASS` in
`compex2/config.py`). What differs between buildings is only their **style**:

- **façade**: balcony projection and loggia recess (1.2, 1.4 or 1.6 m) in zones A and B, on storeys 1–3;
- **roof**: none, a 0.6 m parapet, or a canopy that projects over the façade by the balcony depth (types rotate B000 none, B001 parapet, B002 canopy, ...);
- orientation of the façade (used only by the sun measurements).

The five variants of a building: `flat` (the bare mass, no balconies, no roof feature: the model **input**),
`balcony`, `loggia`, `mixAB`, `mixBA` (with that building's roof feature). The edit region is zone A, zone B and a
roof zone (the 0.8 m band above the roof, over the footprint and out over the façade); everything else is the mass,
which every output keeps exactly. Running `data` on cases made by the older generator (different masses)
regenerates them automatically; a model trained on the old data must be trained again.

## The data, in the original format

| File | Contents |
|---|---|
| `splits/style_facade_20.txt` | 20 style exemplars: balcony and loggia versions of the 10 training buildings, each with its building's roof, alternating (B000_balcony, B000_loggia, B001_balcony, ...) |
| `splits/content_facade_train.txt` | 10 flat training buildings |
| `splits/content_facade_test.txt` | the 2 held-out acceptance buildings (B006_flat, B011_flat) |
| `splits/content_facade_dev.txt` | the 2 development buildings (B003_flat, B012_flat), for tuning |
| `splits/style_facade_check.txt`, `content_facade_check.txt` | the small set used by `check` |
| `splits/content_facade_ui.txt` | all 14 flat buildings (held-out first), for `ui`: its list shows 8 names at a time and needs more than 8 |
| `data/facade/<shape>/model_depth_fusion.binvox` | the shape, 512³ (each 0.1 m case voxel = 4×4×4), read by the original loader exactly as ShapeNet shapes are |
| `data/facade/<flat shape>/edit_region.binvox` | the case's edit region: where a balcony may be added or a loggia cut |
| `data/facade/export.json` | which case each shape came from, its checksum, and the frame transform |

The frame: the case grid (x along the façade, y outward, z up) is turned into the original "y is up"
frame by a rotation (no mirror). It is then moved up by 0.8 m, because the original `get_voxel_bbox()`
treats coarse index 0 as "not set" and would cut off the ground-floor row. The original loader
(`--input_size 32 --output_size 128`) turns each file into the 128 grid, so the coarse input cell is 0.4 m.

## Changes to the original code

Each change is marked `# FACADE:` in the code.

| File | Change | Why it is needed |
|---|---|---|
| `main.py` | sets `PYTORCH_ENABLE_MPS_FALLBACK=1` | on Apple silicon, the one 3D op MPS lacks (`max_pool3d`) then runs on the CPU instead of stopping |
| `modelAE.py` `__init__` | picks the Apple-silicon GPU (`mps`) when there is no CUDA, unless `FACADE_DEVICE=cpu` | the original knows only CUDA or CPU. `run.sh` sets `FACADE_DEVICE=cpu` by default, because MPS keeps a compiled graph of 2–4 GB for every new input shape and every façade has its own crop shape: measured on this Mac, the driver memory reached 20 GB after 7 buildings and training stopped with "MPS backend out of memory". On the CPU the same step takes about 7 s (about 5 s on MPS) and memory stays at about 7.6 GB. `DEVICE=mps bash facade/run.sh check` still uses the GPU for the small check. |
| `modelAE.py` content loading (training, `--prepvox` and `--ui`) | if a content shape has `edit_region.binvox`, the crop window, the generator mask and the content discriminator mask also cover that region | the original generator mask is the coarse shape dilated by one coarse cell (0.4 m), so a deeper balcony cannot be generated. On the held-out cases the original mask covers 25–29 % of the balcony cells; with the region it covers 100 %. Shapes without the file behave as in the original. |

| `modelAE.py` `facade_keep_mass` (used by `--prepvox` and `--ui`) | outside the edit region the output is replaced by the input building | the building mass must not change; only façade and roof zones are styled |
| `modelAE.py` `launch_ui` | hovering over the style map updates the output (the original needs the button held); a point on or near a style picture, or outside the blend area, picks that one style; outputs of visited blends are cached; the two views are drawn again only when they change; the renderer runs on the same device as the model; the current blend is named under the output | on this Mac a view takes ~0.4 s to draw and the original drew both on every loop, so the window did not respond; with the cache an idle window costs nothing, a new blend ~1 s on the Apple GPU, a visited one ~0.4 s |

Everything else is byte-identical to the original checkout. The validation step checks this.

## What `evaluate` measures

`--prepvox` writes `output_for_eval/output_content_<i>_style_<j>.binvox` for at most 20 contents and the
first 16 styles (an original limit), which here means 8 balcony and 8 loggia exemplars. `evaluate`:

1. puts each output back on its case: same crop as `modelAE.py`, minus the 0.8 m shift, inverse rotation;
2. ingests it against the case that matches the style. A balcony style on B006_flat is compared with B006_balcony. The raw output is kept; the composite takes the output only inside the edit region, so protected cells stay exact;
3. measures per zone: detected intervention, projection or recess depth, floating parts, floor kept, spill outside the edit region, area proxies and solar access;
4. writes a 3D viewer per output and runs `facade/validation/report.md`. The model rows pass only if each zone shows the expected intervention within ±0.4 m of the case depth.

### The mass is kept exactly

The network decides every voxel inside its generator mask (the coarse building grown by 0.4 m, plus the edit
region), so its raw output can redraw walls and roof edges. The mass must stay as given, so outside the edit region
(zones A, B and the roof zone) the output is replaced by the input building:
in what `--prepvox` writes and what `--ui` shows (`modelAE.py` `facade_keep_mass`; `FACADE_KEEP_MASS=0` shows the raw output), and in the composite `evaluate` measures. The performance page's "Mass changed outside zones" column says how
much the raw output strayed before that.

### Performance page (`facade/results/performance.html`)

One table per building: **Before** (flat), **Designed target** (the rule-based balcony/loggia version) and every
model output. Columns: hours of direct sun on the windows on 21 March, 21 June and 21 December (more in winter is
better, less in summer is better: less overheating and glare), usable outdoor floor area and its sun, interior floor
area, and a one-line reading. Sun is sampled hourly 7:00–17:00 at latitude 40° with no neighbouring buildings
(`compex2/config.py` `SOLAR`). This is solar access, not interior daylight or thermal comfort, which need rooms,
materials, weather and a validated simulation (for example Radiance / EnergyPlus).

## Checked before handing over

The checks were run in a throwaway copy, with no training.

Measured on this Mac (Apple M6, 16 GB):

- Step 2 exports 34 shapes in 1 min. The original `get_vox_from_binvox_1over2` reads them back exactly.
- The original `IM_AE` preprocessing loads the check split on `mps`. With the edit region, the generator mask covers every added or removed cell of the targets.
- One generator forward pass runs on `mps`.
- The original `--prepvox` runs on these files with an untrained checkpoint.
- `evaluate` was given the true targets cut exactly like the model's outputs, and all 257 model checks pass, so the mapping back onto the cases is exact.

Not yet checked: the training loop itself (the backward pass and optimiser on `mps`). That is what `check` is for.

## The one check you do by hand

`browser_check_recorded` in the report stays "not run" until someone records an interactive browser
check of the result viewers. Open a viewer, paste `facade/toolkit/browser_check.js` into the browser
console, and collect the results in one JSON file, keyed by viewer path. Then run
`python3 facade/facade.py record-browser-check --results results.json --browser "Safari 18"`.
It is optional: the model rows do not depend on it.
