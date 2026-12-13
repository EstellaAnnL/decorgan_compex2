"""Write a reading copy of every .py file of this repository as a Jupyter notebook in facade/notebooks/.

Each notebook splits its file into cells: imports, settings, one cell per function, and for a class one cell for
its header plus one cell per method. A markdown cell above each code cell says what it does. Every line of the
.py file appears exactly once, in order, so nothing is hidden.

The notebooks are for reading. The program still runs from the .py files (bash facade/run.sh ...); editing a
notebook changes nothing, and a method cell cannot run on its own because it belongs inside its class.
Run again after changing a .py file:  python3 facade/toolkit/make_notebooks.py
"""

import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "facade", "notebooks")
SKIP_DIRS = {".venv", "build", "notebooks", "__pycache__", ".git", "checkpoint", "data", "samples", "output_for_eval"}

# What each file is for (paths relative to the repository root).
FILES = {
    # DECOR-GAN (original)
    "main.py": "Entry point of the original program. Reads the command-line options and calls one function of the model: train, test, prepvox, ui, ...",
    "modelAE.py": "The DECOR-GAN model wrapper `IM_AE`: loads the data, trains the generator and discriminator, tests, writes evaluation voxels and runs the GUI.",
    "modelAE_GD.py": "The two neural networks of DECOR-GAN: the generator (adds detail to a coarse voxel shape in a chosen style) and the discriminator (judges whether small 3D patches look real, per style).",
    "utils.py": "Helpers: read .binvox voxel files, write .ply meshes and a small voxel ray-caster that draws the preview pictures.",
    "binvox_rw.py": "Reads and writes .binvox voxel files (third-party, by Daniel Maturana).",
    "binvox_rw_faster.py": "Faster .binvox reader/writer used for evaluation output.",
    "setup.py": "Builds the Cython helper `cutils` (run once by `run.sh setup`).",
    "evalAE.py": "Original quantitative metrics (IOU, LP, Div) on the --prepvox outputs.",
    "evalFID.py": "Original FID metric on rendered views of outputs.",
    "evalResNet.py": "Trains the classifier used by the original FID / Cls metrics.",
    # DECOLLAGE (original)
    "modelAEPM.py": "The DECOLLAGE model wrapper `IM_AE`: loads style shapes with part labels, augments them, trains a coarse-to-fine generator with one discriminator per level, tests with a style per part.",
    "modelAEP_GD.py": "The neural networks of DECOLLAGE: a multi-level generator (16 -> 256 in four x2 steps) and the per-level discriminators.",
    "gui/gui_demo.py": "DECOLLAGE's own editing GUI (Open3D): paint a coarse voxel shape with part labels and detail it. Needs open3d, not installed here.",
    # facade layer (ours)
    "facade/facade.py": "Command-line front of the facade tools: generate, data, show, preview, evaluate, validate. `run.sh` calls it.",
    "facade/toolkit/facade_data.py": "Bridges facade cases and this repository: exports cases to the original data format and splits, and reads the model outputs back for evaluation.",
    "facade/toolkit/binvox_np.py": "Fast numpy .binvox reader/writer used by the export (same file format as the original).",
    "facade/toolkit/make_notebooks.py": "Writes these notebooks.",
    "facade/toolkit/make_readme_images.py": "Draws the README pictures in docs/images/ from the facade cases: the five variants, the roof types, the edit zones and (DECOLLAGE) the part labels.",
    "facade/toolkit/compex2/config.py": "All fixed numbers of the facade study: voxel size, storey heights, zone sizes, solar sampling (latitude, days, hours).",
    "facade/toolkit/compex2/caseformat.py": "Reads a facade case folder (manifest + voxel grids) into a `Case` object.",
    "facade/toolkit/compex2/dataset.py": "Builds the 14 buildings x 5 variants and their train/dev/test split.",
    "facade/toolkit/compex2/generator.py": "The procedural facade generator: a building mass, then balconies or loggias in zones A and B.",
    "facade/toolkit/compex2/grid.py": "The bit-packed voxel grid `Vox` (pure Python) and its set operations.",
    "facade/toolkit/compex2/transform.py": "Axis transform between the case grid (x along facade, y out, z up) and the model grid.",
    "facade/toolkit/compex2/ingest.py": "Takes a model output, checks it, keeps the raw grid, composites it onto the building (edit zones only) and measures it.",
    "facade/toolkit/compex2/metrics.py": "Measurements of one grid: added/removed volume per zone, outdoor and interior floor area, sun on windows and outdoor spaces.",
    "facade/toolkit/compex2/solar.py": "Sun positions and voxel ray marching: does a point see the sun at a given hour?",
    "facade/toolkit/compex2/performance.py": "Writes results/performance.html: sun and space, before vs designed target vs model.",
    "facade/toolkit/compex2/pipeline.py": "Runs ingestion for the procedural reference cases and rebuilds the results index.",
    "facade/toolkit/compex2/viewer.py": "Writes the self-contained 3D viewer pages (WebGL) and the results index.",
    "facade/toolkit/compex2/show.py": "`run.sh show`: the interactive 3D window for one case or building.",
    "facade/toolkit/compex2/explorer.py": "Browser page listing all cases.",
    "facade/toolkit/compex2/mesh.py": "Turns voxels into a triangle mesh (exposed faces only) for the viewers.",
    "facade/toolkit/compex2/preview.py": "The step summary pages facade/preview/<step>.html.",
    "facade/toolkit/compex2/trace.py": "Traces one case through export and back, to show the data mapping.",
    "facade/toolkit/compex2/validate.py": "All checks of facade/validation/report.md.",
}

# What important functions and methods do ("file:Class.method" or "file:function").
DEFS = {
    # DECOR-GAN modelAE.py
    "modelAE.py:IM_AE.__init__": "Set-up: reads the options, builds generator and discriminator, loads every **style** shape (detailed exemplars) and **content** shape (coarse inputs) into memory as cropped voxel grids with their masks, and draws the preview pictures `a_style_0.png` / `a_content_0.png`.",
    "modelAE.py:IM_AE.facade_edit_region": "**Facade addition.** Reads `edit_region.binvox` of a content shape: the cells where a balcony may be added or a loggia cut.",
    "modelAE.py:IM_AE.get_style_voxel_Dmask": "Discriminator mask of a style shape: where the discriminator should look (the occupied coarse cells, upsampled).",
    "modelAE.py:IM_AE.get_voxel_input_Dmask_mask": "From a detailed shape: the coarse **input** (max-pooled by the upsample rate), the **discriminator mask**, and the **generator mask** (coarse shape dilated by one cell). The generator can only put voxels inside that mask, which is why the building mass can still change by up to one coarse cell (0.4 m).",
    "modelAE.py:IM_AE.get_voxel_bbox": "Bounding box of the occupied cells, in coarse units, used to crop each shape.",
    "modelAE.py:IM_AE.get_voxel_mask_exact": "The coarse shape blown back up to full resolution (blocky), for pictures.",
    "modelAE.py:IM_AE.crop_voxel": "Cuts a shape out of the 256 grid around its bounding box, with a margin.",
    "modelAE.py:IM_AE.recover_voxel": "Pastes a cropped result back into the full grid.",
    "modelAE.py:IM_AE.load": "Loads the newest checkpoint (generator, discriminator, style codes).",
    "modelAE.py:IM_AE.save": "Saves a checkpoint and keeps the last few.",
    "modelAE.py:IM_AE.model_dir": "Checkpoint folder name: `<data_style>_ae`.",
    "modelAE.py:IM_AE.train": "**Training loop.** Each epoch visits every content shape with a random style: (1) discriminator step: real style patches vs generated patches; (2) generator step: fool the discriminator (`loss_g`) and, for a style shape's own coarse copy, rebuild the style shape (`loss_r`). Prints the losses, saves a checkpoint and the epoch picture `samples/<step>/<epoch>_0.png`.",
    "modelAE.py:IM_AE.test": "Draws the first contents x styles as pictures and a t-SNE map of the learned style codes.",
    "modelAE.py:IM_AE.prepare_voxel_style": "Writes the style shapes for the original metrics.",
    "modelAE.py:IM_AE.prepare_voxel_for_eval": "`--prepvox`: runs the generator for every test content x the first styles and writes `output_for_eval/output_content_<i>_style_<j>.binvox`. `run.sh test` uses this; `run.sh evaluate` reads the files.",
    "modelAE.py:IM_AE.prepare_voxel_for_FID": "Writes voxels for the original FID metric.",
    "modelAE.py:IM_AE.render_fake_for_eval": "Renders generated shapes for FID.",
    "modelAE.py:IM_AE.render_real_for_eval": "Renders real shapes for FID.",
    "modelAE.py:IM_AE.launch_ui": "**The GUI** (`run.sh ui`, the window of the demo video): t-SNE map of styles on the right, output on the left (drag to rotate), content list at the bottom. Clicking the map blends the 3 nearest style codes.",
    # DECOR-GAN modelAE_GD.py
    "modelAE_GD.py:discriminator": "Patch discriminator: 3D convolutions over a voxel grid; outputs one real/fake score per style plus one global score for every small patch.",
    "modelAE_GD.py:generator": "Generator for x4 upsampling (32 -> 128): 3D convolutions on the coarse input, the style code injected at every layer, then upsampling; the output is multiplied by the generator mask.",
    "modelAE_GD.py:generator_halfsize": "Generator variant for other resolution settings.",
    "modelAE_GD.py:generator_halfsize_x8": "Generator variant for x8 upsampling.",
    # DECOR-GAN utils.py
    "utils.py:get_vox_from_binvox": "Reads a 512^3 .binvox into a 256^3 grid.",
    "utils.py:get_vox_from_binvox_1over2": "Reads a .binvox at half resolution (128 of detail, centred in a 256 grid): the 32 -> 128 setting used here.",
    "utils.py:voxel_renderer": "Tiny voxel ray-caster that draws the grey preview pictures and the GUI views.",
    # DECOLLAGE modelAEPM.py
    "modelAEPM.py:IM_AE.__init__": "Set-up: options, the multi-level generator and its discriminators, and the style shapes with their **part labels** (segmentation: here 1 = zone A, 2 = zone B, 3 = rest).",
    "modelAEPM.py:IM_AE.get_voxel_input_Smask_Dmasks_Jmasks": "From a shape and its part labels: the coarse input, the per-part style mask, and the masks each level's discriminator and losses use.",
    "modelAEPM.py:IM_AE.get_style_voxel_lod": "The style shape at every level of detail (32, 64, 128, 256), one target per generator level.",
    "modelAEPM.py:IM_AE.progressive_gaussian_blur": "Smooths a voxel grid step by step; used to make the lower levels of detail.",
    "modelAEPM.py:IM_AE.get_downsampled_segmentation_voxel": "Part labels at coarser resolutions.",
    "modelAEPM.py:IM_AE._get_voxel_augmentation": "One random augmented copy of a style shape (rescaled, re-cropped).",
    "modelAEPM.py:IM_AE.get_voxel_augmentation": "Picks a style shape (or a combination) and augments it. `num_augmentation` copies are made before training (2560 by default; the slow, memory-hungry part).",
    "modelAEPM.py:IM_AE.train": "**Training loop**, level by level: generator and discriminators trained with adversarial and reconstruction losses at each level of detail.",
    "modelAEPM.py:IM_AE.test": "Loads the checkpoint and details the test shapes with a style per part.",
    "modelAEPM.py:IM_AE.facade_test_assign": "**Facade addition.** `--assign A=..,B=..`: gives zone A and zone B each a chosen style, runs the generator and writes `.ply` + `.npz` for `run.sh evaluate`.",
    "modelAEPM.py:IM_AE.prepare_coarse_voxel": "Writes coarse content shapes for viewing.",
    "modelAEPM.py:IM_AE.prepare_segmented_coarse_voxel": "Writes coarse content shapes coloured by part.",
    "modelAEPM.py:IM_AE.prepare_voxel_for_eval": "Writes outputs for the original metrics.",
}

SECTIONS = [  # markdown for runs of plain statements, by a keyword they contain
    ("add_argument", "**Command-line options.** Every `--option` you can pass, with its default."),
    ("FLAGS.train", "**Dispatch.** Builds the model and runs the one action the options asked for."),
    ("config.train", "**Dispatch.** Builds the model and runs the one action the options asked for."),
]


def nb_cell(kind, text):
    lines = text.splitlines(True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def first_para(doc):
    return doc.strip().split("\n\n")[0].replace("\n", " ") if doc else ""


def start_line(node, lines):
    """First line of a node, moved up over its decorators and the comment block right above it."""
    s = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    while s > 1 and lines[s - 2].strip().startswith("#"):
        s -= 1
    return s


def describe_stmts(rel, code):
    for key, text in SECTIONS:
        if key in code:
            return text
    if all(l.strip().startswith(("import ", "from ")) or not l.strip() or l.strip().startswith("#") for l in code.splitlines()):
        return "**Imports.**"
    return "**Module-level settings and statements.**"


def describe_def(rel, qual, node):
    d = DEFS.get("%s:%s" % (rel, qual))
    if not d:
        d = first_para(ast.get_docstring(node))
    kind = "class" if isinstance(node, ast.ClassDef) else ("method" if "." in qual else "function")
    args = ""
    if not isinstance(node, ast.ClassDef):
        args = "(" + ", ".join(a.arg for a in node.args.args) + ")"
    head = "### `%s%s` (%s)" % (qual, args, kind)
    return head + ("\n\n" + d if d else "")


def segments(body, lines, lo, hi):
    """Split lines lo..hi (1-based, inclusive) at the statements of `body`; yields (node or None, first, last)."""
    starts = [(start_line(n, lines), n) for n in body]
    out = []
    if starts and starts[0][0] > lo:
        out.append((None, lo, starts[0][0] - 1))
    for i, (s, n) in enumerate(starts):
        e = starts[i + 1][0] - 1 if i + 1 < len(starts) else hi
        out.append((n, s, e))
    return out


def text(lines, a, b):
    t = "".join(lines[a - 1:b]).rstrip("\n")
    return t + "\n" if t.strip() else ""


def build(rel, src):
    lines = src.splitlines(True)
    tree = ast.parse(src)
    cells = [nb_cell("markdown", "# `%s`\n\n%s\n\n> Reading copy made by `facade/toolkit/make_notebooks.py`. The program runs from `%s`; "
                     "editing this notebook changes nothing. Every line of the file is below, in order, split into cells.%s" % (
                         rel, FILES.get(rel, first_para(ast.get_docstring(tree)) or ""), rel,
                         " Cells marked **FACADE** contain our changes to the original." if "# FACADE" in src else ""))]
    pending = []          # consecutive plain statements of one kind are shown as one cell
    pending_cat = [None]

    def flush():
        if pending:
            code = "".join(text(lines, a, b) for a, b in pending)
            if code.strip():
                cells.append(nb_cell("markdown", describe_stmts(rel, code) + facade_note(code)))
                cells.append(nb_cell("code", code.rstrip("\n")))
            pending[:] = []

    for node, a, b in segments(tree.body, lines, 1, len(lines)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            flush()
            code = text(lines, a, b)
            cells.append(nb_cell("markdown", describe_def(rel, node.name, node) + facade_note(code)))
            cells.append(nb_cell("code", code.rstrip("\n")))
        elif isinstance(node, ast.ClassDef):
            flush()
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            first = start_line(methods[0], lines) if methods else b + 1
            code = text(lines, a, min(first - 1, b))
            cells.append(nb_cell("markdown", describe_def(rel, node.name, node) +
                                 ("\n\nIts %d methods follow, one cell each." % len(methods) if methods else "") + facade_note(code)))
            cells.append(nb_cell("code", code.rstrip("\n")))
            body = [n for n in node.body if start_line(n, lines) >= first]
            for m, ma, mb in segments(body, lines, first, b):
                mcode = text(lines, ma, mb)
                if not mcode:
                    continue
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cells.append(nb_cell("markdown", describe_def(rel, "%s.%s" % (node.name, m.name), m) + facade_note(mcode)))
                else:
                    cells.append(nb_cell("markdown", "Class-level statements of `%s`." % node.name))
                cells.append(nb_cell("code", mcode.rstrip("\n")))
        elif node is None:                # comments/licence before the first statement
            pending.append((a, b))
        else:
            seg = "".join(lines[node.lineno - 1:node.end_lineno])
            cat = "imp" if isinstance(node, (ast.Import, ast.ImportFrom)) else (
                "args" if "add_argument" in seg or "ArgumentParser" in seg or "parse_args" in seg else "code")
            if pending and pending_cat[0] is not None and cat != pending_cat[0]:
                flush()                   # imports, options and the rest go to separate cells
            pending_cat[0] = cat
            pending.append((a, b))
    flush()
    # every line exactly once
    joined = "".join("".join(c["source"]) + "\n" for c in cells if c["cell_type"] == "code")
    assert [l for l in joined.splitlines() if l.strip()] == [l.rstrip("\n") for l in lines if l.strip()], rel
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def facade_note(code):
    return "\n\n**FACADE**: this cell contains a change to the original, marked `# FACADE:`." if "# FACADE" in code else ""


def main():
    written = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, REPO)
            src = open(path, encoding="utf-8", errors="replace").read()
            try:
                nb = build(rel, src)
            except SyntaxError as e:          # e.g. Python 2 files among the original data-preparation scripts
                nb = {"cells": [nb_cell("markdown", "# `%s`\n\nNot split (not valid Python 3: %s). Whole file below." % (rel, e.msg)),
                                nb_cell("code", src)], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
            out = os.path.join(OUT, rel[:-3] + ".ipynb")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as f:
                json.dump(nb, f, indent=1)
            written.append((rel, out, sum(1 for c in nb["cells"] if c["cell_type"] == "code")))
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("# Notebooks: reading copies of every .py file\n\nMade by `python3 facade/toolkit/make_notebooks.py`. "
                "Open one in VS Code to read it cell by cell; the program itself runs from the .py files.\n\n"
                "| Notebook | Cells | What the file does |\n|---|---|---|\n")
        for rel, out, n in written:
            f.write("| [%s](%s) | %d | %s |\n" % (rel, os.path.relpath(out, OUT), n, FILES.get(rel, "")))
    print("wrote %d notebooks to %s" % (len(written), os.path.relpath(OUT, REPO)))


if __name__ == "__main__":
    sys.exit(main())
