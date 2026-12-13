"""Per-step previews: a short terminal summary plus facade/preview/<step>.html.

    python3 facade/facade.py preview <step> [--open]

Steps match facade/run.sh: setup, data, check, train, test, evaluate. Every page is
self-contained and links to the 3D viewers it summarises.
"""

import glob
import html
import json
import os
import subprocess

import re

from . import config as C

STEPS = ["setup", "data", "check", "train", "test", "evaluate"]

CSS = """body{font:14px -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#1f2328;max-width:1200px}
h1{font-size:20px}h2{font-size:16px;margin-top:26px}table{border-collapse:collapse;margin:8px 0}
td,th{border-bottom:1px solid #e4e0da;padding:5px 10px;text-align:left;vertical-align:top}th{background:#f4f2ee}
.ok{color:#1a7f37;font-weight:600}.bad{color:#b00020;font-weight:600}.muted{color:#6a6560}
nav a{margin-right:10px}pre{background:#f6f5f2;padding:10px;white-space:pre-wrap;word-break:break-word}table{max-width:100%}"""


def _load(p):
    with open(p) as f:
        return json.load(f)


def _esc(v):
    return html.escape(str(v))


def _table(head, rows):
    out = ["<table><tr>%s</tr>" % "".join("<th>%s</th>" % _esc(h) for h in head)]
    for r in rows:
        out.append("<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r))
    out.append("</table>")
    return "".join(out)


def _badge(ok, yes="PASS", no="FAIL"):
    return '<span class="ok">%s</span>' % yes if ok else '<span class="bad">%s</span>' % no


def _link(href, text):
    return '<a href="%s">%s</a>' % (_esc(href), _esc(text))


def _loss_chart(log, keys):
    """Inline SVG line chart of per-epoch losses."""
    if not log:
        return "<p class='muted'>No epochs logged.</p>"
    W, H, P = 720, 260, 40
    vals = [r[k] for r in log for k in keys if k in r]
    lo, hi = min(vals), max(vals)
    hi = hi if hi > lo else lo + 1
    n = max(1, len(log) - 1)
    colors = ["#2a9d8f", "#e76f51", "#3d5a80", "#8d5fb3", "#c9a227", "#6a6560"]
    parts = ['<svg viewBox="0 0 %d %d" style="width:100%%;max-width:%dpx;background:#fff;border:1px solid #e4e0da">' % (W, H, W)]
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#bbb"/>' % (P, H - P, W - 10, H - P))
    parts.append('<text x="4" y="%d" font-size="11">%.3g</text><text x="4" y="%d" font-size="11">%.3g</text>' % (P, hi, H - P, lo))
    for i, k in enumerate(keys):
        pts = " ".join("%.1f,%.1f" % (P + (W - P - 10) * j / n, (H - P) - (H - 2 * P) * (r[k] - lo) / (hi - lo))
                       for j, r in enumerate(log) if k in r)
        c = colors[i % len(colors)]
        parts.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (c, pts))
        parts.append('<text x="%d" y="%d" font-size="12" fill="%s">%s</text>' % (P + 10 + 112 * i, 18, c, _esc(k)))
    parts.append('<text x="%d" y="%d" font-size="11">epoch</text></svg>' % (W - 50, H - 10))
    return "".join(parts)


# ------------------------------------------------------------------ steps

def _setup(ctx):
    py = os.path.join(ctx["root"], ".venv", "bin", "python")
    if not os.path.exists(py):
        return ["No .venv yet: run `bash facade/run.sh setup`."], "<p class='bad'>No .venv found.</p>"
    code = ("import json,sys,numpy,scipy,sklearn,torch,cv2,h5py,mcubes;print(json.dumps({'python':sys.version.split()[0],"
            "'numpy':numpy.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'torch':torch.__version__,"
            "'opencv':cv2.__version__,'h5py':h5py.__version__,'cuda':torch.cuda.is_available(),"
            "'mps':torch.backends.mps.is_available()}))")
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if r.returncode:
        return ["Environment check failed:", r.stderr.strip()[-500:]], "<pre>%s</pre>" % _esc(r.stderr)
    env = json.loads(r.stdout)
    built = glob.glob(os.path.join(ctx["root"], "cutils*.so"))
    env["cutils (compiled helper)"] = os.path.basename(built[0]) if built else "NOT BUILT"
    lines = ["%s: %s" % (k, v) for k, v in env.items()]
    return lines, _table(["Package", "Version / available"], [[_esc(k), _esc(v)] for k, v in env.items()])


def _cases(ctx):
    cdir = os.path.join(ctx["build"], "cases")
    if not os.path.exists(os.path.join(cdir, "index.json")):
        return ["No cases yet: run `bash facade/run.sh data`."], ""
    idx = _load(os.path.join(cdir, "index.json"))
    split_of = {b: s for s, ids in idx["splits"].items() for b in ids}
    rows = []
    for b in idx["buildings"]:
        rows.append([_esc(b["id"]), _esc(split_of[b["id"]]), "%.1f x %.1f m" % (b["width_m"], b["depth_m"]),
                     "%d x %.1f m" % (b["storeys"], b["floor_height_m"]), "%d&deg;" % b["facade_azimuth_deg"],
                     "%.1f m" % b["balcony_depth_m"], "%.1f m" % b["loggia_depth_m"]])
    body = ("<h2>Buildings (%d) and splits</h2>" % len(rows) +
            _table(["Building", "Split", "Footprint", "Storeys", "Facade faces", "Balcony depth", "Loggia depth"], rows) +
            "<p>%d cases (flat, balcony, loggia, mixAB, mixBA per building). Look at any of them in 3D with "
            "<code>bash facade/run.sh show B006_mixAB</code>.</p>" % len(idx["cases"]))
    lines = ["%d buildings: train %s | dev %s | acceptance %s" % (len(rows), ", ".join(idx["splits"]["train"]),
             ", ".join(idx["splits"]["dev"]), ", ".join(idx["splits"]["acceptance"])),
             "%d cases in facade/cases/" % len(idx["cases"])]
    return lines, body


def _export(ctx):
    p = os.path.join(ctx["root"], "data", "facade", "export.json")
    if not os.path.exists(p):
        return ["No exported data yet: run `bash facade/run.sh data`."], ""
    ex = _load(p)
    roles = {}
    for n, r in ex["shapes"].items():
        roles.setdefault(r["role"], []).append(n)
    lines = ["data/: %d shapes (%s), binvox %d^3, shift %s" % (len(ex["shapes"]), ", ".join(
        "%d %s" % (len(v), k) for k, v in sorted(roles.items())), ex["binvox_dim"], ex["shift_model_cells"])]
    splits = []
    for s in sorted(glob.glob(os.path.join(ctx["root"], "splits", "*facade*.txt"))):
        names = [x.strip() for x in open(s) if x.strip()]
        splits.append([_esc("splits/" + os.path.basename(s)), len(names), _esc(", ".join(names))])
        lines.append("  splits/%s: %d" % (os.path.basename(s), len(names)))
    rows = [[_esc(n), _esc(r["role"]), _esc(r["case_id"]), _esc(r["folder"]),
             _esc(", ".join(k for k in ("edit_region", "segmentation") if k in r) or "-")]
            for n, r in sorted(ex["shapes"].items())]
    body = ("<h2>Split files (what main.py reads)</h2>" + _table(["File", "Shapes", "Names"], splits) +
            "<h2>Shapes in data/</h2>" + _table(["Shape", "Role", "From case", "Folder", "Extra files"], rows))
    return lines, body


def _trace(ctx):
    lines, body = [], ""
    if C.METHOD == "decorgan":
        p = os.path.join(ctx["build"], "traces", "decorgan_mask_trace.json")
        if os.path.exists(p):
            rows = _load(p)["rows"]
            tab = [[_esc(r["case"]), "%d / %d" % (r["stock_mask_covers_added"], r["added_cells"]),
                    "%d / %d" % (r["project_mask_covers_added"], r["added_cells"]),
                    _badge(r["project_mask_covers_added"] == r["added_cells"], "covers all", "blocks edits")] for r in rows]
            stock_bad = sum(1 for r in rows if r["stock_mask_covers_added"] < r["added_cells"])
            lines.append("generator mask: the original mask blocks balcony cells in %d of %d cases; with the edit region "
                         "(FACADE change) it covers all: %s" % (stock_bad, len(rows),
                                                                all(r["project_mask_covers_added"] == r["added_cells"] for r in rows)))
            body += ("<h2>Generator mask: where DECOR-GAN may put geometry</h2>" +
                     _table(["Case", "Original mask covers added cells", "With edit region", ""], tab))
            for v in sorted(glob.glob(os.path.join(ctx["build"], "traces", "decorgan_mask_*.html"))):
                body += "<p>" + _link(os.path.relpath(v, ctx["pdir"]), "3D view of the masks: " + os.path.basename(v)) + "</p>"
    else:
        p = os.path.join(ctx["build"], "traces", "decollage_conditioning_trace.json")
        if os.path.exists(p):
            tab = []
            for r in _load(p)["rows"]:
                for zn, v in sorted(r["parts"].items()):
                    tab.append([_esc(r["case"]), _esc(zn), "%.0f%%" % (100 * v["z_field_fraction"]),
                                "%.0f%%" % (100 * v["seg_channel_fraction_occupancy"]), _badge(v["z_field_fraction"] >= 0.75)])
            lines.append("zone conditioning: the style field reaches %s of each zone's coarse cells" % ", ".join(t[2] for t in tab))
            body += ("<h2>DECOLLAGE zone conditioning (from a flat coarse shape)</h2>" +
                     _table(["Case", "Zone", "Style field reaches", "Segmentation channel reaches", "&ge; 75%"], tab))
    return lines, body


def _data(ctx):
    l1, b1 = _cases(ctx)
    l2, b2 = _export(ctx)
    l3, b3 = _trace(ctx)
    return l1 + l2 + l3, b1 + b2 + b3


EPOCH_RE = re.compile(r"Epoch: \[(\d+)/(\d+)\][, ]*time: ([0-9.]+)(?:, level: (\d+))?, (.*)")


def parse_log(path):
    """Per-epoch losses from the original training printout (DECOLLAGE: summed over levels)."""
    epochs = {}
    for line in open(path, errors="replace"):
        mt = EPOCH_RE.search(line)
        if not mt:
            continue
        e = epochs.setdefault(int(mt.group(1)), {"epoch": int(mt.group(1)), "of": int(mt.group(2)), "seconds": float(mt.group(3))})
        e["seconds"] = float(mt.group(3))
        for kv in mt.group(5).split(","):
            if ":" in kv:
                k, v = kv.split(":", 1)
                try:
                    e[k.strip()] = e.get(k.strip(), 0.0) + float(v)
                except ValueError:
                    pass
    return [epochs[k] for k in sorted(epochs)]


LABEL = "margin:4px;padding:1px 5px;font-size:12px;background:rgba(255,255,255,.85);border:1px solid #ddd"


def _how_to_read(step):
    """Plain-language guide to the training page (DECOR-GAN only; DECOLLAGE logs other losses)."""
    if C.METHOD != "decorgan":
        return ""
    return """<div style='background:#fff;border:1px solid #e4e0da;padding:12px 16px;margin:12px 0'>
<h2 style='margin-top:0'>How to read this page</h2>
<p><b>This page is a report card, not the model.</b> To <i>use</i> the trained model the way the
<a href='https://youtu.be/xIQ0aslpn8g'>DECOR-GAN GUI demo</a> does (rotate the output, click a style, pick a building), run
<code>bash facade/run.sh ui</code>.</p>
<ol>
<li><b>The chart</b> shows four numbers per epoch. Two players learn against each other:
the <i>generator</i> adds detail to a plain (flat) building, and the <i>discriminator</i> tries to tell its output from a real
balcony/loggia façade.
<ul><li><code>loss_r</code>: how far the generator is from rebuilding a style façade from its own coarse copy. It should go down.</li>
<li><code>loss_g</code>: how much the generator fails to fool the discriminator.</li>
<li><code>loss_d_real</code>, <code>loss_d_fake</code>: how much the discriminator misjudges real and generated façades.</li></ul>
For a GAN these three do not all fall; healthy is: no <code>nan</code>, no value exploding, <code>loss_r</code> trending down.</li>
<li><b>The newest-epoch rows</b>: one row per training building: its <i>coarse input</i> (0.4 m blocks) next to
<i>the generator's output</i> in the style picked at random that epoch. These pictures come from the original code's
fixed, almost straight-on camera, so a balcony sticking out or a loggia cut in shows up only as faint edges and shading.
To see depth, rotate it in <code>bash facade/run.sh ui</code> or in the 3D viewers made by <code>evaluate</code>.</li>
<li><b>Style exemplars</b>: the 20 detailed façades the model learns from. <b>Content shapes</b>: the flat buildings it details.</li>
</ol></div>"""


def _training(ctx, step):
    path = os.path.join(ctx["build"], "logs", step + ".log")
    if not os.path.exists(path):
        return ["No %s log yet: run `bash facade/run.sh %s`." % (step, step)], ""
    log = parse_log(path)
    keys = ["loss_d_real", "loss_d_fake", "loss_r", "loss_g"] + (["loss_a", "loss_u"] if C.METHOD == "decollage" else [])
    finite = all(all(e[k] == e[k] and abs(e[k]) != float("inf") for k in keys if k in e) for e in log)
    tail = open(path, errors="replace").read().strip().splitlines()[-12:]
    cks = sorted(glob.glob(os.path.join(ctx["root"], "checkpoint", "*", "*.pth")), key=os.path.getmtime)
    last = log[-1] if log else {}
    lines = ["%s: %d epoch(s) logged, %.0f s, finite losses: %s" % (step, len(log), last.get("seconds", 0), finite),
             "last epoch: " + (", ".join("%s=%.4f" % (k, last[k]) for k in keys if k in last) or "-"),
             "newest checkpoint: " + (os.path.relpath(cks[-1], ctx["root"]) if cks else "none")]
    body = _how_to_read(step) + ("<p>Finite losses: %s &nbsp; Newest checkpoint: <code>%s</code></p>" % (
            _badge(finite and bool(log)), _esc(os.path.relpath(cks[-1], ctx["root"]) if cks else "none")) +
            _loss_chart(log, keys) + "<h2>End of facade/logs/%s.log</h2><pre>%s</pre>" % (step, _esc("\n".join(tail))))
    # images are embedded (Safari does not load file:// images from a parent folder)
    sdir = os.path.join(ctx["root"], "samples", step)
    epochs = sorted(glob.glob(os.path.join(sdir, "[0-9]*_0.png")), key=os.path.getmtime)
    # the original draws every picture as a 4 x 8 grid of pairs: shape i at row i//4, columns (i%4)*2 and (i%4)*2+1
    names = {"train": ("style_facade_20", "content_facade_train"), "check": ("style_facade_check", "content_facade_check")}.get(step)
    def split(n):
        p = os.path.join(ctx["root"], "splits", "%s.txt" % n)
        return [l.strip() for l in open(p) if l.strip()] if C.METHOD == "decorgan" and os.path.exists(p) else []
    styles, contents = (split(names[0]), split(names[1])) if names else ([], [])
    shown = [(epochs[-1], "Newest epoch (%s): each pair = coarse input &rarr; generated output" % os.path.basename(epochs[-1]).split("_")[0],
              contents, ("coarse input (0.4 m blocks)", "generated output (0.1 m)"))] if epochs else []
    shown += [(os.path.join(sdir, f), t, n, lab) for f, t, n, lab in (
        ("a_style_0.png", "Style exemplars: each pair = its coarse copy &rarr; the detailed façade the model imitates", styles, ("its coarse copy", "detailed façade")),
        ("a_content_0.png", "Content shapes: the flat buildings the model details (coarse, 0.4 m blocks)", contents, ("coarse input", "")))
        if os.path.exists(os.path.join(sdir, f))]
    import base64
    for im, title, nm, (l0, l1) in shown:
        data = base64.b64encode(open(im, "rb").read()).decode()
        body += "<h2>%s</h2><p class='muted'>%s</p>" % (title, _esc(os.path.relpath(im, ctx["root"])))
        if not nm:  # unknown order: the whole picture
            body += "<img style='max-width:100%%;border:1px solid #e4e0da' src='data:image/png;base64,%s'>" % data
            continue
        # one row per shape, cut out of the same embedded picture with CSS (no image library needed)
        css = "data-%d" % len(body)
        body += "<style>.%s{width:220px;height:220px;display:inline-block;border:1px solid #e4e0da;background:url(data:image/png;base64,%s) no-repeat;background-size:800%% 400%%}</style>" % (css, data)
        rows = ""
        for i, n in enumerate(nm[:16]):
            r, c = i // 4, (i % 4) * 2
            tile = lambda col: "<div class='%s' style='background-position:%.4f%% %.4f%%'></div>" % (css, 100.0 * col / 7, 100.0 * r / 3)
            rows += "<tr><td><b>%s</b></td><td>%s<br><span class='muted'>%s</span></td>%s</tr>" % (
                _esc(n), tile(c), l0, ("<td>%s<br><span class='muted'>%s</span></td>" % (tile(c + 1), l1)) if l1 else "")
        body += "<table>%s</table>" % rows
    return lines, body


def _test(ctx):
    if C.METHOD == "decorgan":
        files = sorted(glob.glob(os.path.join(ctx["root"], "output_for_eval", "output_content_*_style_*.binvox")))
        where = "output_for_eval/"
    else:
        files = sorted(glob.glob(os.path.join(ctx["root"], "samples", "test", "*", "*.npz")))
        where = "samples/test/"
    if not files:
        return ["No test outputs yet in %s: run `bash facade/run.sh test`." % where], ""
    lines = ["%d output files in %s" % (len(files), where)] + ["  " + os.path.relpath(f, ctx["root"]) for f in files[:12]]
    body = "<p>Raw outputs of the original test command. <code>bash facade/run.sh evaluate</code> measures them.</p>" + \
        _table(["File"], [[_esc(os.path.relpath(f, ctx["root"]))] for f in files])
    return lines, body


def _evaluate(ctx):
    l1, b1 = _inference(ctx, C.METHOD)
    l2, b2 = _validate(ctx)
    idx = os.path.join(ctx["build"], "results", "index.html")
    perf = os.path.join(ctx["build"], "results", "performance.html")
    link = "<p>%s</p>" % _link(os.path.relpath(idx, ctx["pdir"]), "All result viewers") if os.path.exists(idx) else ""
    if os.path.exists(perf):
        link = "<p><b>%s</b></p>" % _link(os.path.relpath(perf, ctx["pdir"]), "Performance: does the new facade give better sun?") + link
    return l1 + l2, link + "<h2>Results</h2>" + b1 + "<h2>Validation</h2>" + b2


def _expected(ctx, method, case_id):
    """Expected class per zone, from the acceptance criteria written before any model output."""
    p = os.path.join(ctx["build"], "validation", "criteria.json")
    if os.path.exists(p):
        for r in _load(p).get(method + "_acceptance", []):
            if r["case"] == case_id:
                return r["expected"]
    v = case_id.split("_", 1)[-1]
    return {"mixAB": {"A": "balcony", "B": "loggia"}, "mixBA": {"A": "loggia", "B": "balcony"}}.get(v, {"A": v, "B": v})


def _inference(ctx, method):
    rows, lines = [], []
    for p in sorted(glob.glob(os.path.join(ctx["build"], "results", method, "*", "*", "ingest.json"))):
        d = os.path.dirname(p)
        info = _load(p)
        m = _load(os.path.join(d, "metrics.json"))
        g = m["composite"]["geometry"]
        exp = _expected(ctx, method, info["case_id"])
        zs = []
        for z in ("A", "B"):
            zz = g["zones"][z]
            ok = zz["detected"] == exp.get(z)
            depth = zz["projection"]["median_m"] if zz["detected"] == "balcony" else zz["recess"]["median_m"]
            zs.append("%s %s (%.2f m) %s" % (z, _esc(zz["detected"]), depth, _badge(ok, "ok", "expected " + _esc(exp.get(z)))))
        rows.append([_esc(info["case_id"]), _esc(json.dumps(info.get("style_assignment", {}))), "<br>".join(zs),
                     _esc(info["raw_spill_cells_outside_edit_mask"]), _esc(g["floating_components"]),
                     _link(os.path.relpath(os.path.join(d, "viewer.html"), ctx["pdir"]), "open 3D")])
        lines.append("%s %s: A=%s B=%s, raw spill %d, floating %d" % (
            info["case_id"], info.get("run_label", ""), g["zones"]["A"]["detected"], g["zones"]["B"]["detected"],
            info["raw_spill_cells_outside_edit_mask"], g["floating_components"]))
    if not rows:
        return ["No ingested %s results yet." % method], ""
    return lines, _table(["Case", "Style assignment", "Composited result per zone", "Raw spill cells", "Floating parts", "Viewer"], rows)


def _validate(ctx):
    p = os.path.join(ctx["build"], "validation", "report.json")
    if not os.path.exists(p):
        return ["No validation report yet: run `bash facade/run.sh evaluate`."], ""
    r = _load(p)
    c = r["counts"]
    bad = [x for x in r["rows"] if x["status"] != "PASS"]
    lines = ["Overall %s: %d pass, %d fail, %d not run" % (r["overall"], c["PASS"], c["FAIL"], c["NOT RUN"])]
    lines += ["  %s %s %s" % (x["status"], x["check"], x["case"] or "") for x in bad[:15]]
    stages = _table(["Stage", "Pass", "Fail", "Not run"], [[_esc(s), v["PASS"], v["FAIL"], v["NOT RUN"]] for s, v in sorted(r["stages"].items())])
    fails = _table(["Status", "Stage", "Check", "Case", "Observed", "Expected"],
                   [[_esc(x["status"]), _esc(x["stage"]), _esc(x["check"]), _esc(x["case"] or ""),
                     _esc(json.dumps(x["observed"], default=str)[:200]), _esc(json.dumps(x["expected"], default=str)[:150])] for x in bad])
    body = "<p>Overall: %s</p>" % _badge(r["overall"] == "PASS") + stages + "<h2>Failing or not run</h2>" + (fails if bad else "<p>None.</p>")
    return lines, body


def build(step, root, build_dir):
    pdir = os.path.join(build_dir, "preview")
    if not os.path.isdir(pdir):
        os.makedirs(pdir)
    ctx = {"root": root, "build": build_dir, "pdir": pdir}
    fn = {"setup": _setup, "data": _data, "check": lambda c: _training(c, "check"),
          "train": lambda c: _training(c, "train"), "test": _test, "evaluate": _evaluate}[step]
    lines, body = fn(ctx)
    nav = "<nav>%s</nav>" % "".join(_link(s + ".html", s) for s in STEPS)
    title = "%s - step: %s" % ({"decorgan": "DECOR-GAN", "decollage": "DECOLLAGE"}.get(C.METHOD, ""), step)
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>%s</title><style>%s</style></head><body>%s"
            "<h1>%s</h1><pre>%s</pre>%s</body></html>" % (_esc(title), CSS, nav, _esc(title), _esc("\n".join(lines)), body))
    out = os.path.join(pdir, step + ".html")
    with open(out, "w") as f:
        f.write(page)
    return lines, out
