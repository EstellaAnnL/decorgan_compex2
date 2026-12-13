"""Standalone, offline HTML viewer (inline data + WebGL, no external assets)."""

import base64
import gzip
import html
import json
import os

from . import config as C
from .mesh import classified_quads

PANEL_ORDER = ("flat", "target", "raw", "composite")
PANEL_TITLES = {
    "flat": "Flat reference",
    "target": "Procedural target",
    "raw": "Candidate - RAW (before compositing)",
    "composite": "Candidate - COMPOSITED (edit mask applied)",
}


def _b64gz(vox):
    return base64.b64encode(gzip.compress(vox.packed(), 9)).decode("ascii")


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return "%.3f" % v
    return html.escape(str(v))


def metrics_rows(metrics_by_role):
    """Key figures (label, {role: value})."""
    def g(m, *path):
        for p in path:
            if m is None:
                return None
            m = m.get(p) if isinstance(m, dict) else None
        return m

    def total(m, key):
        rows = g(m, "spatial", "storeys") or []
        return round(sum(r.get(key, 0) or 0 for r in rows), 3)

    spec = [
        ("Zone A detected", lambda m: g(m, "geometry", "zones", "A", "detected")),
        ("Zone A projection median / max (m)", lambda m: "%s / %s" % (_fmt(g(m, "geometry", "zones", "A", "projection", "median_m")), _fmt(g(m, "geometry", "zones", "A", "projection", "max_m")))),
        ("Zone A recess median / max (m)", lambda m: "%s / %s" % (_fmt(g(m, "geometry", "zones", "A", "recess", "median_m")), _fmt(g(m, "geometry", "zones", "A", "recess", "max_m")))),
        ("Zone B detected", lambda m: g(m, "geometry", "zones", "B", "detected")),
        ("Zone B projection median / max (m)", lambda m: "%s / %s" % (_fmt(g(m, "geometry", "zones", "B", "projection", "median_m")), _fmt(g(m, "geometry", "zones", "B", "projection", "max_m")))),
        ("Zone B recess median / max (m)", lambda m: "%s / %s" % (_fmt(g(m, "geometry", "zones", "B", "recess", "median_m")), _fmt(g(m, "geometry", "zones", "B", "recess", "max_m")))),
        ("Added solid volume (m3, material proxy)", lambda m: g(m, "geometry", "added_volume_m3")),
        ("Removed volume (m3)", lambda m: g(m, "geometry", "removed_volume_m3")),
        ("Changed cells outside edit mask", lambda m: g(m, "geometry", "changed_cells_outside_edit_mask")),
        ("Floating components", lambda m: g(m, "geometry", "floating_components")),
        ("Detached added components", lambda m: g(m, "geometry", "detached_added_components")),
        ("Enclosed floor area, all storeys (m2, proxy)", lambda m: total(m, "enclosed_area_m2_proxy")),
        ("Outdoor floor area, all storeys (m2, proxy)", lambda m: total(m, "outdoor_floor_area_m2_proxy")),
        ("Direct sun, fixed glazing points (mean fraction)", lambda m: g(m, "solar_summary", "glazing_fixed_mean")),
        ("Direct sun, candidate glazing points (mean fraction)", lambda m: g(m, "solar_summary", "glazing_candidate_mean")),
        ("Direct sun, fixed outdoor points (mean fraction)", lambda m: g(m, "solar_summary", "outdoor_fixed_mean")),
    ]
    roles = [r for r in PANEL_ORDER if r in metrics_by_role]
    rows = []
    for label, fn in spec:
        rows.append((label, [_fmt(fn(metrics_by_role[r])) for r in roles]))
    return roles, rows


def write_scene(path, case, panels, meta, metrics_by_role, titles=None):
    """panels: dict role -> Vox (roles from PANEL_ORDER); titles overrides panel captions."""
    src = case.vox("flat")
    L = case.L
    scene_panels = []
    for role in PANEL_ORDER:
        if role not in panels:
            continue
        v = panels[role]
        scene_panels.append({"role": role, "title": (titles or {}).get(role, PANEL_TITLES[role]),
                             "quads": classified_quads(src, v), "bits": _b64gz(v)})
    zones = []
    for zn in ("A", "B"):
        x0, x1 = L["zones"][zn]
        zones.append({"name": zn, "box": [x0, x1, L["edit_y"][0], L["edit_y"][1], L["edit_z"][0], L["edit_z"][1]],
                      "assigned": case.m["intervention"]["assignment"][zn]})
    roles, rows = metrics_rows(metrics_by_role)
    table = ["<table><tr><th>Measure</th>%s</tr>" % "".join("<th>%s</th>" % html.escape(PANEL_TITLES[r].split(" (")[0]) for r in roles)]
    for label, vals in rows:
        table.append("<tr><td>%s</td>%s</tr>" % (html.escape(label), "".join("<td>%s</td>" % v for v in vals)))
    table.append("</table>")
    sol = next(iter(metrics_by_role.values()))["solar"]
    notes = ("Solar: %s. Latitude %.1f&deg;, days %s, solar hours %s-%s (%d daylight samples), facade azimuth %d&deg;. %s. "
             "Area figures are geometric proxies (see metrics.json for the method); interior daylight and thermal comfort are not modelled."
             % (html.escape(sol["measure"]), sol["settings"]["latitude_deg"],
                ", ".join(sol["settings"]["day_labels"]), sol["settings"]["solar_hours"][0],
                sol["settings"]["solar_hours"][-1], sol["daylight_samples"], sol["facade_azimuth_deg"],
                html.escape(sol["settings"]["context"])))
    data = {
        "shape": list(case.shape), "voxel_m": C.VOXEL_M, "origin_m": case.m["grid_origin_m"],
        "local_origin_cells": [L["gx0"], L["fy"], 0],
        "center": [L["gx0"] + L["W"] / 2.0, L["fy"] - L["D"] / 2.0 + 6, L["H"] / 2.0],
        "src": _b64gz(src), "edit": _b64gz(case.vox("edit_mask")),
        "panels": scene_panels, "zones": zones,
        "section_default": (L["inter"]["A"][0] + L["inter"]["A"][1]) // 2,
        "section_zone": {zn: (L["inter"][zn][0] + L["inter"][zn][1]) // 2 for zn in ("A", "B")},
        "facade_azimuth_deg": case.m["north"]["facade_azimuth_deg"],
    }
    info = [("Method", meta.get("method", "")), ("Case", case.id),
            ("Building", case.m["parent_building_id"] + " (" + case.m["split"] + ")"),
            ("Style assignment", meta.get("style_assignment_text", "")),
            ("Checkpoint", meta.get("checkpoint_id", "")),
            ("Procedural design", ", ".join("%s: %s" % (k, v) for k, v in sorted(case.m["intervention"]["assignment"].items()))),
            ("Facade azimuth", "%d deg (bearing of outward normal +y)" % case.m["north"]["facade_azimuth_deg"]),
            ("Grid", "%s cells at %.2f m" % ("x".join(str(s) for s in case.shape), C.VOXEL_M))]
    info_html = "".join("<div><b>%s</b> %s</div>" % (html.escape(k), html.escape(str(v))) for k, v in info)
    page = (TEMPLATE.replace("%%TITLE%%", html.escape("%s - %s" % (meta.get("method", ""), case.id)))
            .replace("%%INFO%%", info_html)
            .replace("%%TABLE%%", "".join(table))
            .replace("%%NOTES%%", notes)
            .replace("%%DATA%%", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "w") as f:
        f.write(page)
    return path


def write_index(path, entries, title="CompEx2 results"):
    rows = []
    for e in entries:
        rows.append("<tr><td><a href=\"%s\">%s</a></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                    % (html.escape(e["href"]), html.escape(e["case_id"]), html.escape(e["method"]),
                       html.escape(e.get("assignment", "")), html.escape(e.get("split", "")),
                       html.escape(e.get("summary", ""))))
    page = INDEX.replace("%%TITLE%%", html.escape(title)).replace("%%ROWS%%", "".join(rows))
    with open(path, "w") as f:
        f.write(page)
    return path


INDEX = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>%%TITLE%%</title>
<style>body{font:14px -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222}table{border-collapse:collapse}
td,th{border-bottom:1px solid #ddd;padding:6px 10px;text-align:left}th{background:#f4f2ee}</style></head>
<body><h1>%%TITLE%%</h1><p><b><a href="performance.html">Performance: sun on windows and outdoor space, before vs designed vs model</a></b></p><p>Open any scene directly from disk; every page is self-contained.</p>
<table><tr><th>Case</th><th>Method</th><th>Assignment</th><th>Split</th><th>Zone result (composited)</th></tr>%%ROWS%%</table></body></html>
"""

TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>%%TITLE%%</title>
<style>
:root{--ret:#b9b4aa;--add:#2a9d8f;--rem:#e76f51;--ink:#1f2328}
body{margin:0;font:13px -apple-system,Helvetica,Arial,sans-serif;color:var(--ink);background:#faf9f7}
header{padding:10px 16px;border-bottom:1px solid #e4e0da;background:#fff}
header h1{font-size:16px;margin:0 0 6px}
.info{display:flex;flex-wrap:wrap;gap:4px 18px}
.info b{color:#6a6560;font-weight:600;margin-right:4px}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid #e4e0da}
button{font:inherit;padding:4px 10px;border:1px solid #c9c3bb;border-radius:5px;background:#fff;cursor:pointer}
button:hover{background:#f1eee9}
.legend span{display:inline-flex;align-items:center;margin-right:12px}
.legend i{width:12px;height:12px;display:inline-block;margin-right:5px;border-radius:2px}
#wrap{position:relative;margin:10px 16px}
#gl{width:100%;height:640px;display:block;background:#fff;border:1px solid #e4e0da;border-radius:6px;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none;outline:none}
.hint{color:#6a6560;padding:6px 16px 0}
.plabel{position:absolute;font-weight:600;background:rgba(255,255,255,.85);padding:2px 6px;border-radius:4px;pointer-events:none}
#sections{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:0 16px}
#sections figure{margin:0;background:#fff;border:1px solid #e4e0da;border-radius:6px;padding:6px}
#sections canvas{width:100%;image-rendering:pixelated;display:block;background:#fff}
#sections figcaption{font-weight:600;margin-bottom:4px}
section.metrics{margin:14px 16px 30px}
table{border-collapse:collapse;background:#fff}
td,th{border-bottom:1px solid #eee;padding:4px 10px;text-align:left;vertical-align:top}
th{background:#f4f2ee}
.note{color:#5d5852;max-width:1100px;line-height:1.4}
#err{color:#b00020;font-weight:600;padding:0 16px}
</style></head>
<body>
<header><h1>%%TITLE%%</h1><div class="info">%%INFO%%</div></header>
<div class="controls">
 <button id="reset">Reset view</button><button id="vfront">Front</button><button id="voblique">Oblique</button><button id="vside">Side</button><button id="vtop">Top</button>
 <span><button id="rl" title="rotate left">&#9664;</button><button id="rr" title="rotate right">&#9654;</button><button id="ru" title="tilt up">&#9650;</button><button id="rd" title="tilt down">&#9660;</button><button id="zi" title="zoom in">+</button><button id="zo" title="zoom out">&minus;</button></span>
 <label><input type="checkbox" id="clip"> Cut 3D at section</label>
 <label><input type="checkbox" id="ghost" checked> Show removed (ghost)</label>
 <label><input type="checkbox" id="zones" checked> Edit zones</label>
 <span class="legend"><span><i style="background:var(--ret)"></i>retained</span><span><i style="background:var(--add)"></i>added</span><span><i style="background:var(--rem)"></i>removed</span><span><i style="background:#3d5a80"></i>zone A</span><span><i style="background:#8d5fb3"></i>zone B</span><span style="color:#888">axes: x red, y(out) green, z blue at local origin</span></span>
</div>
<div id="err"></div>
<div class="hint">Rotate: drag, two-finger swipe, or arrow keys &middot; Zoom: pinch, &#8984;/ctrl + swipe, or +/&minus;</div>
<div id="wrap"><canvas id="gl"></canvas></div>
<div class="controls">Section through x = <input type="range" id="sx" min="0" max="127" style="width:280px"> <span id="sxv"></span>
 <button id="secA">Zone A centre</button><button id="secB">Zone B centre</button>
 <span class="note">Section plane is the same in every panel; outward (+y) is to the right, up is up. Dashed outline = edit mask.</span></div>
<div id="sections"></div>
<section class="metrics"><h2>Key figures</h2>%%TABLE%%<p class="note">%%NOTES%%</p></section>
<script id="scene" type="application/json">%%DATA%%</script>
<script>
"use strict";
const S = JSON.parse(document.getElementById('scene').textContent);
const [NX,NY,NZ] = S.shape;
const COL = {retained:[0.725,0.706,0.667], added:[0.165,0.616,0.561], removed:[0.906,0.435,0.318]};
async function unb64gz(s){
  const bin = Uint8Array.from(atob(s), c => c.charCodeAt(0));
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser lacks DecompressionStream; use a current Chrome, Edge, Firefox or Safari.');
  const ds = new DecompressionStream('gzip');
  const buf = await new Response(new Blob([bin]).stream().pipeThrough(ds)).arrayBuffer();
  return new Uint8Array(buf);
}
function bit(a,x,y,z){ const i=(x*NY+y)*NZ+z; return (a[i>>3]>>(i&7))&1; }
// grid (x,y,z) -> GL (x, z, -y), a proper rotation
function P(x,y,z){ return [x-S.center[0], z-S.center[2], -(y-S.center[1])]; }
function N(a,d){ const n=[0,0,0]; n[a]=d; return [n[0], n[2], -n[1]]; }
const OTHER = {0:[1,2],1:[0,2],2:[0,1]};
function buildMesh(quads, color, alpha){
  const pos=[], nor=[], col=[], gx=[];
  for (const q of quads){
    const [a,d,p,u0,u1,v0,v1]=q, [ua,va]=OTHER[a];
    const cs=[[u0,v0],[u1,v0],[u1,v1],[u0,v0],[u1,v1],[u0,v1]];
    const n=N(a,d);
    for (const [u,v] of cs){ const g=[0,0,0]; g[a]=p; g[ua]=u; g[va]=v;
      pos.push(...P(g[0],g[1],g[2])); nor.push(...n); col.push(...color, alpha); gx.push(g[0]); }
  }
  return {pos:new Float32Array(pos), nor:new Float32Array(nor), col:new Float32Array(col), gx:new Float32Array(gx), n:pos.length/3};
}
function boxLines(b, color){
  const [x0,x1,y0,y1,z0,z1]=b, c=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]];
  const e=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]], pos=[],col=[],nor=[],gx=[];
  for (const [i,j] of e){ for (const k of [i,j]){ pos.push(...P(...c[k])); col.push(...color,1); nor.push(0,0,0); gx.push(-1e9);} }
  return {pos:new Float32Array(pos), nor:new Float32Array(nor), col:new Float32Array(col), gx:new Float32Array(gx), n:pos.length/3};
}
const cv=document.getElementById('gl');
const gl=cv.getContext('webgl',{antialias:true});
if(!gl){ document.getElementById('err').textContent='WebGL is not available in this browser.'; }
const VS=`attribute vec3 p;attribute vec3 n;attribute vec4 c;attribute float gx;uniform mat4 M;varying vec3 vn;varying vec4 vc;varying float vg;varying vec3 vp;
void main(){gl_Position=M*vec4(p,1.0);vn=n;vc=c;vg=gx;vp=p;}`;
const FS=`precision mediump float;varying vec3 vn;varying vec4 vc;varying float vg;varying vec3 vp;uniform float clipOn;uniform float clipX;uniform vec3 eye;
void main(){ if(clipOn>0.5 && vg>clipX+0.001) discard;
 if(length(vn)<0.5){gl_FragColor=vc;return;}
 vec3 L1=normalize(vec3(0.45,0.8,0.35)); vec3 V=normalize(eye-vp);
 if(dot(vn,V)<0.0){gl_FragColor=vec4(0.25,0.25,0.28,vc.a);return;}
 float s=0.38+0.27*max(dot(vn,L1),0.0)+0.38*max(dot(vn,V),0.0);
 gl_FragColor=vec4(vc.rgb*s,vc.a);}`;
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o;}
let prog, loc={};
function upload(m){ const b={n:m.n}; for (const k of ['pos','nor','col','gx']){ b[k]=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b[k]); gl.bufferData(gl.ARRAY_BUFFER,m[k],gl.STATIC_DRAW);} return b; }
function bind(b){ const sizes={pos:3,nor:3,col:4,gx:1}, names={pos:'p',nor:'n',col:'c',gx:'gx'};
  for (const k in sizes){ gl.bindBuffer(gl.ARRAY_BUFFER,b[k]); gl.enableVertexAttribArray(loc[names[k]]); gl.vertexAttribPointer(loc[names[k]],sizes[k],gl.FLOAT,false,0,0);} }
const cam={yaw:0,pitch:0,dist:0};
function resetCam(kind){
  const r=Math.max(NX,NZ); cam.dist=r*1.55;
  const v={front:[0,0.05],oblique:[-0.65,0.38],side:[-1.5708,0.05],top:[0,1.45]}[kind||'oblique'];
  cam.yaw=v[0]; cam.pitch=v[1]; draw(); }
function persp(f,a,n,fa){const t=1/Math.tan(f/2);return [t/a,0,0,0,0,t,0,0,0,0,(fa+n)/(n-fa),-1,0,0,2*fa*n/(n-fa),0];}
function mul(a,b){const o=new Array(16).fill(0);for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)o[j*4+i]+=a[k*4+i]*b[j*4+k];return o;}
function lookAt(e,t,u){const z=norm(sub(e,t)),x=norm(cross(u,z)),y=cross(z,x);return [x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1];}
function sub(a,b){return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];} function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];} function norm(a){const l=Math.hypot(...a);return [a[0]/l,a[1]/l,a[2]/l];}
let meshes=[], ghost=[], zoneB=null, axesB=null, secX=S.section_default;
const labels=[];
function draw(){
  if(!gl||!prog) return;
  const dpr=window.devicePixelRatio||1, W=cv.clientWidth, H=cv.clientHeight;
  if(cv.width!==W*dpr||cv.height!==H*dpr){cv.width=W*dpr;cv.height=H*dpr;}
  gl.enable(gl.SCISSOR_TEST); gl.clearColor(1,1,1,1);
  gl.scissor(0,0,cv.width,cv.height); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const np=meshes.length, cols=np>2?2:np, rows=Math.ceil(np/cols), pw=cv.width/cols, ph=cv.height/rows;
  // grid +y (outward) maps to GL -Z, so yaw 0 puts the camera outside the facade
  const eye=[cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw), cam.dist*Math.sin(cam.pitch), -cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw)];
  const V=lookAt(eye,[0,0,0],[0,1,0]), Pm=persp(0.75,pw/ph,1,4000), M=mul(Pm,V);
  gl.useProgram(prog); gl.uniformMatrix4fv(loc.M,false,new Float32Array(M)); gl.uniform3fv(loc.eye,eye);
  gl.uniform1f(loc.clipOn, document.getElementById('clip').checked?1:0); gl.uniform1f(loc.clipX, secX+0.5);
  for(let i=0;i<np;i++){
    const cx=i%cols, cy=rows-1-Math.floor(i/cols);
    gl.viewport(cx*pw,cy*ph,pw,ph); gl.scissor(cx*pw,cy*ph,pw,ph);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true);
    for(const b of meshes[i]){ if(b.n){bind(b); gl.drawArrays(gl.TRIANGLES,0,b.n);} }
    bind(axesB); gl.drawArrays(gl.LINES,0,axesB.n);
    if(document.getElementById('zones').checked){ bind(zoneB); gl.drawArrays(gl.LINES,0,zoneB.n); }
    if(document.getElementById('ghost').checked && ghost[i].n){ gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); bind(ghost[i]); gl.drawArrays(gl.TRIANGLES,0,ghost[i].n); gl.depthMask(true); }
    const lb=labels[i]; lb.style.left=(cx*W/cols+8)+'px'; lb.style.top=((rows-1-cy)*H/rows+8)+'px';
  }
}
function setupGL(){
  prog=gl.createProgram(); gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS)); gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS)); gl.linkProgram(prog);
  for(const a of ['p','n','c','gx']) loc[a]=gl.getAttribLocation(prog,a);
  for(const u of ['M','clipOn','clipX','eye']) loc[u]=gl.getUniformLocation(prog,u);
  const wrap=document.getElementById('wrap');
  for(const p of S.panels){
    meshes.push([upload(buildMesh(p.quads.retained,COL.retained,1)), upload(buildMesh(p.quads.added,COL.added,1))]);
    ghost.push(upload(buildMesh(p.quads.removed,COL.removed,0.35)));
    const d=document.createElement('div'); d.className='plabel'; d.textContent=p.title; wrap.appendChild(d); labels.push(d);
  }
  const zl=[]; for(const z of S.zones){ const m=boxLines(z.box, z.name==='A'?[0.24,0.35,0.5]:[0.55,0.37,0.7]); zl.push(m);}
  const cat=(ms)=>{const o={n:0};for(const k of ['pos','nor','col','gx']){const tot=ms.reduce((s,m)=>s+m[k].length,0);o[k]=new Float32Array(tot);let off=0;for(const m of ms){o[k].set(m[k],off);off+=m[k].length;}}o.n=ms.reduce((s,m)=>s+m.n,0);return o;};
  zoneB=upload(cat(zl));
  const o=S.local_origin_cells, L=20, ax=[];
  for(const [d,c] of [[[L,0,0],[0.85,0.1,0.1]],[[0,L,0],[0.1,0.6,0.1]],[[0,0,L],[0.1,0.2,0.85]]]){
    const m={pos:new Float32Array([...P(o[0],o[1],o[2]),...P(o[0]+d[0],o[1]+d[1],o[2]+d[2])]),nor:new Float32Array(6),col:new Float32Array([...c,1,...c,1]),gx:new Float32Array([-1e9,-1e9]),n:2}; ax.push(m);}
  axesB=upload(cat(ax));
  // Rotate: drag (mouse or trackpad click-drag), two-finger swipe, arrow keys or the rotate buttons.
  // Zoom: pinch, ctrl/cmd + swipe, or the +/- buttons.
  const rot=(dx,dy)=>{cam.yaw-=dx;cam.pitch=Math.max(-1.5,Math.min(1.5,cam.pitch+dy));draw();};
  const zoom=(f)=>{cam.dist=Math.max(20,Math.min(2000,cam.dist*f));draw();};
  window.__rot=rot; window.__zoom=zoom;
  let drag=null;
  cv.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();drag=[e.clientX,e.clientY];try{cv.setPointerCapture(e.pointerId);}catch(_){}cv.style.cursor='grabbing';cv.focus();});
  cv.addEventListener('pointermove',e=>{if(!drag)return;e.preventDefault();rot((e.clientX-drag[0])*0.008,(e.clientY-drag[1])*0.008);drag=[e.clientX,e.clientY];});
  const end=e=>{drag=null;cv.style.cursor='grab';};
  cv.addEventListener('pointerup',end); cv.addEventListener('pointercancel',end); cv.addEventListener('lostpointercapture',end);
  cv.addEventListener('wheel',e=>{e.preventDefault();
    const k=e.deltaMode===1?16:1;
    if(e.ctrlKey||e.metaKey) zoom(Math.exp(e.deltaY*k*0.01));          // pinch on a trackpad arrives as ctrl+wheel
    else if(e.shiftKey) zoom(Math.exp(e.deltaY*k*0.002));
    else rot(e.deltaX*k*0.006, -e.deltaY*k*0.004);                   // two-finger swipe rotates
  },{passive:false});
  let g0=1; // Safari pinch gestures
  cv.addEventListener('gesturestart',e=>{e.preventDefault();g0=e.scale;});
  cv.addEventListener('gesturechange',e=>{e.preventDefault();zoom(g0/e.scale);g0=e.scale;});
  cv.tabIndex=0;
  cv.addEventListener('keydown',e=>{const a={ArrowLeft:[0.1,0],ArrowRight:[-0.1,0],ArrowUp:[0,0.1],ArrowDown:[0,-0.1]}[e.key];
    if(a){e.preventDefault();rot(a[0],a[1]);} else if(e.key==='+'||e.key==='='){zoom(0.85);} else if(e.key==='-'){zoom(1.18);} });
  document.getElementById('rl').onclick=()=>rot(0.26,0); document.getElementById('rr').onclick=()=>rot(-0.26,0);
  document.getElementById('ru').onclick=()=>rot(0,0.2); document.getElementById('rd').onclick=()=>rot(0,-0.2);
  document.getElementById('zi').onclick=()=>zoom(0.8); document.getElementById('zo').onclick=()=>zoom(1.25);
  window.addEventListener('resize',draw);
}
// ---------- 2D sections ----------
let srcBits=null, editBits=null, panelBits=[]; const secCanvases=[];
function drawSections(){
  document.getElementById('sxv').textContent = secX+' (x = '+(S.origin_m[0]+(secX+0.5)*S.voxel_m).toFixed(2)+' m local)';
  for(let i=0;i<S.panels.length;i++){
    const c=secCanvases[i], g=c.getContext('2d'), img=g.createImageData(NY,NZ), cb=panelBits[i];
    for(let z=0;z<NZ;z++)for(let y=0;y<NY;y++){
      const s=bit(srcBits,secX,y,z), v=bit(cb,secX,y,z), e=bit(editBits,secX,y,z);
      let col=[255,255,255];
      if(s&&v) col=[185,180,170]; else if(v) col=[42,157,143]; else if(s) col=[244,186,168];
      if(e){ const edge=!bit(editBits,secX,Math.min(NY-1,y+1),z)||!bit(editBits,secX,Math.max(0,y-1),z)||!bit(editBits,secX,y,Math.min(NZ-1,z+1))||!bit(editBits,secX,y,Math.max(0,z-1));
        if(edge && ((y+z)%4<2)) col=[61,90,128]; }
      const k=((NZ-1-z)*NY+y)*4; img.data[k]=col[0];img.data[k+1]=col[1];img.data[k+2]=col[2];img.data[k+3]=255; }
    g.putImageData(img,0,0);
  }
  draw();
}
(async function main(){
  try{
    srcBits=await unb64gz(S.src); editBits=await unb64gz(S.edit);
    for(const p of S.panels) panelBits.push(await unb64gz(p.bits));
    const sec=document.getElementById('sections');
    for(const p of S.panels){ const f=document.createElement('figure'); const cap=document.createElement('figcaption'); cap.textContent=p.title;
      const c=document.createElement('canvas'); c.width=NY; c.height=NZ; f.appendChild(cap); f.appendChild(c); sec.appendChild(f); secCanvases.push(c); }
    if(gl) setupGL();
    const sx=document.getElementById('sx'); sx.max=NX-1; sx.value=secX;
    sx.addEventListener('input',()=>{secX=+sx.value;drawSections();});
    document.getElementById('secA').onclick=()=>{secX=S.section_zone.A;sx.value=secX;drawSections();};
    document.getElementById('secB').onclick=()=>{secX=S.section_zone.B;sx.value=secX;drawSections();};
    document.getElementById('reset').onclick=()=>resetCam('oblique');
    document.getElementById('vfront').onclick=()=>resetCam('front');
    document.getElementById('voblique').onclick=()=>resetCam('oblique');
    document.getElementById('vside').onclick=()=>resetCam('side');
    document.getElementById('vtop').onclick=()=>resetCam('top');
    for(const id of ['clip','ghost','zones']) document.getElementById(id).onchange=draw;
    resetCam('oblique'); drawSections();
    window.__viewerReady = {panels:S.panels.map(p=>p.title), quads:S.panels.map(p=>[p.quads.retained.length,p.quads.added.length,p.quads.removed.length])};
  }catch(e){ document.getElementById('err').textContent='Viewer error: '+e; console.error(e); }
})();
</script></body></html>
"""
