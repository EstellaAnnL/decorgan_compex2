"""Performance page: does an articulated facade give its rooms and outdoor spaces better sun than before?

Reads every results/**/metrics.json written by ingest and puts, per case, the flat building (before), the
designed target (what a designer would do) and every model output (composited) side by side.

What is measured (from metrics.solar, the same sampled sun rays for every row of a case):
  * window sun hours on each representative day: mean over the glazing points (one per zone and storey,
    moved back to the glass when a loggia recesses it) of the sampled hours with direct sun on the glass.
    Winter sun = passive heating and daylight (more is better); summer sun on glass = overheating and glare
    risk (less is better).
  * outdoor space: usable outdoor floor area (proxy) and its sun hours.
  * interior floor area (proxy) lost to loggias.
These are solar-access and area proxies. Interior daylight (illuminance) and thermal comfort need room models
and a validated simulation and are not computed here.
"""

import glob
import html
import json
import os

from . import config as C

V3 = C.VOXEL_M ** 3
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _compass(az):
    return COMPASS[int((az % 360) / 45.0 + 0.5) % 8]


def _hours(ev, kind, day):
    vals = []
    for p in ev["solar"]["points"]:
        if p["kind"] == kind and p["visibility"] is not None:
            vals.append(sum(1 for d, _ in p["visibility"]["sunlit"] if d == day))
    return (sum(vals) / float(len(vals))) if vals else None


def summarize(ev):
    """Per-evaluation numbers used by the page (ev = one entry of metrics.json)."""
    st = ev["solar"]["settings"]
    days = st["days_of_year"]
    sp = ev["spatial"]["storeys"]
    out_area = sum(r.get("outdoor_floor_area_m2_proxy", 0.0) for r in sp)
    return {
        "window_h": {d: _hours(ev, "glazing_candidate", d) for d in days},
        "outdoor_h": {d: (_hours(ev, "outdoor_fixed", d) if out_area > 0 else None) for d in days},
        "outdoor_m2": round(out_area, 2),
        "interior_m2": round(sum(r["enclosed_area_m2_proxy"] for r in sp), 2),
        "zones": {z: ev["geometry"]["zones"][z]["detected"] for z in ("A", "B")},
    }


def collect(results_dir):
    cases = {}
    for mpath in sorted(glob.glob(os.path.join(results_dir, "**", "metrics.json"), recursive=True)):
        d = os.path.dirname(mpath)
        try:
            m = json.load(open(mpath))
            info = json.load(open(os.path.join(d, "ingest.json")))
        except (OSError, ValueError):
            continue
        cid = info["case_id"]
        c = cases.setdefault(cid, {"case_id": cid, "rows": [], "settings": m["flat"]["solar"]["settings"],
                                    "azimuth": m["flat"]["solar"]["facade_azimuth_deg"],
                                    "flat": summarize(m["flat"]), "target": summarize(m["target"])})
        if info["method"].startswith("procedural") and os.environ.get("PERF_INCLUDE_DEFECTS") != info["method"]:
            continue                     # the procedural run is the target itself; procedural_defects is a validation fixture
        sa = info.get("style_assignment", {})
        c["rows"].append({"method": info["method"], "label": info.get("run_label", ""),
                          "style": ", ".join("%s: %s" % (k, v) for k, v in sorted(sa.items())),
                          "viewer": os.path.relpath(os.path.join(d, "viewer.html"), results_dir),
                          "spill_m3": round(info.get("raw_spill_cells_outside_edit_mask", 0) * V3, 3),
                          "s": summarize(m["composite"])})
    return [cases[k] for k in sorted(cases)]


def _num(v, fmt="%.1f"):
    return "&ndash;" if v is None else fmt % v


def _delta(v, base, better, unit="h"):
    """Value plus a coloured change against the flat building; better = +1 (more is better) or -1."""
    if v is None:
        return "&ndash;"
    if base is None:
        return "%.1f" % v
    dv = v - base
    if abs(dv) < 0.05:
        return "%.1f <span class=d0>&plusmn;0</span>" % v
    cls = "good" if dv * better > 0 else "bad"
    return "%.1f <span class=%s>%+.1f %s</span>" % (v, cls, dv, unit)


def _verdict(s, flat, days):
    """One sentence, in plain words, from the seasonal change of window sun against the flat building."""
    win, summ = days[-1], days[1]          # December, June (config order: March, June, December)
    fw, fs = flat["window_h"][win], flat["window_h"][summ]
    w, su = s["window_h"][win], s["window_h"][summ]
    if None in (fw, fs, w, su):
        return "not measurable"
    dw, ds = w - fw, su - fs
    bits = []
    if ds < -0.05 and dw >= ds:
        bits.append("cuts summer sun on the windows more than winter sun (good shading)")
    elif ds < -0.05:
        bits.append("shades the windows, but takes more winter sun than summer sun (darker, colder in winter)")
    elif dw > 0.05 or ds > 0.05:
        bits.append("lets more sun onto the windows")
    else:
        bits.append("window sun unchanged")
    if s["outdoor_m2"] > 0.5:
        bits.append("adds %.0f m&sup2; of outdoor space" % s["outdoor_m2"])
    lost = flat["interior_m2"] - s["interior_m2"]
    if lost > 0.5:
        bits.append("costs %.0f m&sup2; of interior floor" % lost)
    return "; ".join(bits)


def _table(case):
    st = case["settings"]
    days, labels = st["days_of_year"], st["day_labels"]
    f = case["flat"]
    head = ("<tr><th>Design</th>" + "".join("<th>Window sun<br>%s</th>" % html.escape(l) for l in labels) +
            "<th>Outdoor space</th><th>Outdoor sun<br>%s</th><th>Interior floor</th><th>Mass changed<br>outside zones</th><th>In plain words</th></tr>"
            % html.escape(labels[0]))
    better = {days[0]: 1, days[1]: -1, days[2]: 1}     # equinox, summer (less is better), winter

    def row(name, s, extra="", spill="0"):
        cells = "".join("<td>%s</td>" % _delta(s["window_h"][d], f["window_h"][d], better.get(d, 1)) for d in days)
        return ("<tr><td>%s%s</td>%s<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class=v>%s</td></tr>" % (
            name, extra, cells, _delta(s["outdoor_m2"], f["outdoor_m2"], 1, "m&sup2;"),
            _num(s["outdoor_h"][days[0]]), _delta(s["interior_m2"], f["interior_m2"], 1, "m&sup2;"), spill,
            "before" if s is f else _verdict(s, f, days)))
    rows = [row("<b>Before</b> (flat)", f),
            row("<b>Designed target</b>", case["target"], "<br><span class=muted>zones A %s, B %s</span>" % (
                case["target"]["zones"]["A"], case["target"]["zones"]["B"]))]
    for r in case["rows"]:
        rows.append(row("<a href='%s'>%s</a>" % (html.escape(r["viewer"]), html.escape(r["method"])), r["s"],
                        "<br><span class=muted>%s<br>zones A %s, B %s</span>" % (
                            html.escape(r["style"] or r["label"]), r["s"]["zones"]["A"], r["s"]["zones"]["B"]),
                        "%.2f m&sup3; (raw, removed)" % r["spill_m3"]))
    return "<table>%s%s</table>" % (head, "".join(rows))


def write_page(results_dir):
    cases = collect(results_dir)
    path = os.path.join(results_dir, "performance.html")
    st = cases[0]["settings"] if cases else C.SOLAR
    body = []
    for c in cases:
        body.append("<h2>%s <span class=muted>&middot; facade faces %s (%.0f&deg;) &middot; %d model output(s)</span></h2>%s" % (
            html.escape(c["case_id"]), _compass(c["azimuth"]), c["azimuth"], len(c["rows"]), _table(c)))
    page = PAGE.replace("%%BODY%%", "".join(body) or "<p>No results yet: run <code>bash facade/run.sh evaluate</code>.</p>")
    page = page.replace("%%SETTINGS%%", html.escape("latitude %.1f&deg;; %s; %s; %s" % (
        st["latitude_deg"], ", ".join(st["day_labels"]), st["time_basis"], st["context"]))).replace("&amp;deg;", "&deg;")
    with open(path, "w") as fh:
        fh.write(page)
    return path, cases


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Facade performance</title>
<style>body{font:14px -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222;max-width:1300px}
table{border-collapse:collapse;margin-bottom:26px}td,th{border-bottom:1px solid #ddd;padding:6px 10px;text-align:left;vertical-align:top}
th{background:#f4f2ee;font-weight:600}.good{color:#1d7a5f;font-weight:600}.bad{color:#b4442c;font-weight:600}.d0{color:#888}
.muted{color:#6a6560;font-weight:normal;font-size:12px}.v{max-width:300px}.box{background:#fff8ec;border:1px solid #ecdcbc;padding:10px 14px;line-height:1.45}</style></head>
<body><h1>Does the new facade give better sun?</h1>
<div class=box><b>How to read.</b> Each table is one building. <b>Before</b> is the flat facade, <b>Designed target</b> is the
balcony/loggia version drawn by the generator rules, and each model row is a network output composited onto the building
(the mass outside the edit zones is kept from the original; how much the raw output changed there is in "Mass changed").
Changes against <b>Before</b> are <span class=good>green</span> when better, <span class=bad>red</span> when worse:
more window sun in winter and at the equinox is better (passive heat, daylight); <b>less</b> window sun in summer is better
(less overheating and glare). Window sun = hours with direct sun on the glass, averaged over one point per zone and storey,
1.2 m above the floor.<br>
<b>Limits.</b> This is solar access, not a daylight or comfort simulation: there are no rooms, glass properties or
weather, and the sun is sampled once per hour on three days (%%SETTINGS%%). Interior daylight levels and thermal comfort
need a dedicated tool (for example Radiance / EnergyPlus) on these geometries.</div>
%%BODY%%</body></html>"""
