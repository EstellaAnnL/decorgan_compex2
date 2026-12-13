#!/usr/bin/env python3
"""Façade task for this repository (run from the repository root; run.sh calls it for you).

    python facade/facade.py data                      generate cases (if missing), traces, export to data/ + splits/
    python facade/facade.py show B006_mixAB           interactive 3D window of a case, building or spec JSON
    python facade/facade.py preview <step> [--open]   summary + facade/preview/<step>.html
    python facade/facade.py evaluate [options]        original outputs -> composite, metrics, 3D viewers, validation
    python facade/facade.py validate                  validation report only
    python facade/facade.py record-browser-check --results r.json --browser "Safari 18"

generate/show/preview/validate need only the standard library; data and evaluate need numpy
(and h5py for DECOLLAGE), so run.sh uses .venv/bin/python.
"""

import argparse
import os
import sys

FACADE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(FACADE)
sys.path.insert(0, os.path.join(FACADE, "toolkit"))
sys.dont_write_bytecode = True

from compex2 import config as C  # noqa: E402


def detect_method():
    if os.path.exists(os.path.join(REPO, "modelAE.py")):
        return "decorgan"
    if os.path.exists(os.path.join(REPO, "modelAEPM.py")):
        return "decollage"
    raise SystemExit("facade/ must sit inside the DECOR-GAN or DECOLLAGE repository")


C.METHOD = detect_method()


def cmd_generate(a, log=print):
    from compex2 import dataset, pipeline, validate
    dataset.generate(FACADE, log=log)
    log("criteria: " + validate.write_criteria(FACADE))
    pipeline.run_procedural(FACADE, log=lambda *x: None)
    n = len(pipeline.rebuild_index(FACADE))
    log("procedural targets ingested; results index has %d scenes" % n)


def _cases_stale():
    """True when facade/cases was made by an older generator (buildings with other masses or no roof style)."""
    import json
    p = os.path.join(FACADE, "cases", "index.json")
    if not os.path.exists(p):
        return True
    bs = json.load(open(p))["buildings"]
    return any("roof" not in b or any(b.get(k) != v for k, v in C.MASS.items()) for b in bs)


def cmd_data(a):
    if a.regenerate or _cases_stale():
        if os.path.exists(os.path.join(FACADE, "cases", "index.json")):
            print("facade/cases was made by an older generator: regenerating (one shared mass, facade + roof styles)")
            import shutil
            for d in ("cases", "results", "traces"):
                shutil.rmtree(os.path.join(FACADE, d), ignore_errors=True)
        cmd_generate(a)
    from compex2 import trace
    trace.run(FACADE, log=lambda *x: None)
    import facade_data
    print("exporting for %s (original layout: data/facade/, splits/):" % C.METHOD)
    facade_data.export(C.METHOD, REPO, FACADE)


def cmd_show(a):
    from compex2 import show
    if not a.target:
        raise SystemExit("show needs a case id (B006_mixAB), a building id (B006), a case folder or a spec JSON")
    target = a.target
    if target.endswith(".json") and not os.path.exists(target) and os.path.exists(os.path.join(REPO, target)):
        target = os.path.join(REPO, target)
    try:
        show.run(target, FACADE, not a.no_open, a.md)
    except ValueError as e:
        print("error:", e)
        return 2
    return 0


def cmd_preview(a):
    from compex2 import preview
    step = a.target
    if step not in preview.STEPS:
        raise SystemExit("preview needs a step: " + ", ".join(preview.STEPS))
    lines, page = preview.build(step, REPO, FACADE)
    print("== preview: %s ==" % step)
    print("\n".join(lines))
    print("page:", page)
    if a.open:
        import subprocess
        subprocess.Popen(["open", page], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_evaluate(a):
    import facade_data
    from compex2 import pipeline, validate
    if C.METHOD == "decorgan":
        print("ingesting output_for_eval/ (%s on %s):" % (a.data_style, a.data_content))
        done = facade_data.evaluate_decorgan(REPO, FACADE, a.data_style, a.data_content)
    else:
        print("ingesting %s/:" % a.sample_dir)
        done = facade_data.evaluate_decollage(REPO, FACADE, a.sample_dir)
    if not done:
        print("no model outputs found: run the test step first")
    n = len(pipeline.rebuild_index(FACADE))
    print("results index: %s (%d scenes)" % (os.path.join(FACADE, "results", "index.html"), n))
    return validate.run(FACADE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["generate", "data", "show", "preview", "evaluate", "validate", "record-browser-check"])
    ap.add_argument("target", nargs="?", help="show: case id, building id, case folder or spec JSON; preview: step")
    ap.add_argument("--no-open", action="store_true", help="show: do not open a window")
    ap.add_argument("--md", action="store_true", help="show: static Markdown + PNG renders instead of the 3D window")
    ap.add_argument("--open", action="store_true", help="preview: open the page")
    ap.add_argument("--regenerate", action="store_true", help="data: regenerate facade/cases even if they exist")
    ap.add_argument("--data_style", default="style_facade_20", help="evaluate (DECOR-GAN): style split used for --prepvox")
    ap.add_argument("--data_content", default="content_facade_test", help="evaluate (DECOR-GAN): content split used for --prepvox")
    ap.add_argument("--sample_dir", default="samples/test", help="evaluate (DECOLLAGE): --sample_dir used for --test")
    ap.add_argument("--results", help="record-browser-check: results JSON from toolkit/browser_check.js")
    ap.add_argument("--browser", default="", help="record-browser-check: browser name and version")
    a = ap.parse_args(argv)
    if a.command == "generate":
        cmd_generate(a)
    elif a.command == "data":
        cmd_data(a)
    elif a.command == "show":
        return cmd_show(a)
    elif a.command == "preview":
        return cmd_preview(a)
    elif a.command == "evaluate":
        return cmd_evaluate(a)
    elif a.command == "validate":
        from compex2 import validate
        return validate.run(FACADE)
    elif a.command == "record-browser-check":
        from compex2 import pipeline
        if not a.results:
            ap.error("record-browser-check needs --results")
        print("recorded", pipeline.record_browser_check(FACADE, a.results, a.browser))
    return 0


if __name__ == "__main__":
    sys.exit(main())
