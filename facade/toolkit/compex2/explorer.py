"""Interactive single-case 3D explorer: one self-contained HTML page (WebGL, offline).

Modes: target, flat, and the coarse x4 / x8 grids the models receive. Rotate, zoom,
cut at a section, toggle zones and removed volume; a side panel lists every value
from case.json.
"""

import html
import json
import os

from . import config as C
from .grid import upsample
from .mesh import classified_quads


def _cells_m(v, vs):
    if isinstance(v, list):
        return [_cells_m(x, vs) for x in v]
    return round(v * vs, 3) if isinstance(v, int) else v


def _table(head, rows):
    h = "".join("<th>%s</th>" % html.escape(str(x)) for x in head)
    b = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % html.escape(str(c)) for c in r) for r in rows)
    return "<table><tr>%s</tr>%s</table>" % (h, b)


def info_html(case):
    m, L = case.m, case.L
    b, iv, sem = m["building"], m["intervention"], m["semantics"]
    vs = C.VOXEL_M
    T, F = case.vox("target"), case.vox("flat")
    out = []
    out.append("<h3>Building</h3>" + _table(["Parameter", "Value"], [[k, json.dumps(v)] for k, v in sorted(b.items())]))
    out.append("<h3>Intervention</h3>" + _table(["Parameter", "Value"], [[k, json.dumps(v)] for k, v in sorted(iv.items())]))
    out.append("<h3>Orientation and grid</h3>" + _table(["Item", "Value"], [
        ["facade azimuth", "%s° (bearing of outward normal +y)" % m["north"]["facade_azimuth_deg"]],
        ["grid", "%s cells at %.2f m" % ("×".join(map(str, m["levels"]["fine"]["shape"])), vs)],
        ["grid_origin_m", json.dumps(m["grid_origin_m"])],
        ["axes", "x along facade, y outward, z up"]]))
    out.append("<h3>Layout (cells → m)</h3>" + _table(["Key", "Cells", "Metres"],
               [[k, json.dumps(v), json.dumps(_cells_m(v, vs))] for k, v in sorted(L.items())]))
    if sem["slabs"]:
        out.append("<h3>Balcony slabs</h3>" + _table(["Zone", "Storey", "Box x0,x1,y0,y1,z0,z1 (m)"],
                   [[s["zone"], s["storey"], s["box_m"]] for s in sem["slabs"]]))
    if sem["enclosure"]["subtract_boxes_m"]:
        out.append("<h3>Loggia cuts</h3>" + _table(["#", "Box x0,x1,y0,y1,z0,z1 (m)"],
                   [[i + 1, bx] for i, bx in enumerate(sem["enclosure"]["subtract_boxes_m"])]))
    if sem["outdoor_floors"]:
        tot = sum(o["area_m2"] for o in sem["outdoor_floors"])
        out.append("<h3>Outdoor floors (total %.2f m²)</h3>" % tot + _table(["Zone", "Storey", "Kind", "Level (m)", "Area (m²)"],
                   [[o["zone"], o["storey"], o["kind"], o["z_m"], o["area_m2"]] for o in sem["outdoor_floors"]]))
    out.append("<h3>Glazing</h3>" + _table(["Zone", "Storey", "Plane y (m)", "x (m)", "Sill–head z (m)", "In recess"],
               [[g["zone"], g["storey"], g["plane_y_m"], g["x_m"], g["z_m"], g["moved_to_recess"]] for g in sem["glazing"]]))
    out.append("<h3>Voxel counts</h3>" + _table(["Grid", "Cells", "m³"], [
        ["flat", F.count(), round(F.count() * vs ** 3, 3)], ["target", T.count(), round(T.count() * vs ** 3, 3)],
        ["added", (T - F).count(), round((T - F).count() * vs ** 3, 3)],
        ["removed", (F - T).count(), round((F - T).count() * vs ** 3, 3)]]))
    out.append("<h3>Files</h3>" + _table(["Grid", "File", "Shape", "Kind"],
               [[k, v["file"], "×".join(map(str, v["shape"])), v["kind"]] for k, v in sorted(m["files"].items())]))
    out.append("<details><summary>Full case.json</summary><pre>%s</pre></details>" % html.escape(json.dumps(m, indent=1, sort_keys=True)))
    return "".join(out)


def write_explorer(path, case):
    L, m = case.L, case.m
    F, T = case.vox("flat"), case.vox("target")
    modes = [
        {"key": "target", "title": "Target", "tip": "what should be built", "cell": 1, "quads": classified_quads(F, T)},
        {"key": "flat", "title": "Flat", "tip": "the plain input", "cell": 1, "quads": classified_quads(F, F)},
    ]
    for f, who in ((4, "DECOR-GAN input"), (8, "DECOLLAGE input")):
        cf = upsample(case.vox("flat_coarse_x%d" % f), f)
        ct = upsample(case.vox("target_coarse_x%d" % f), f)
        modes.append({"key": "x%d" % f, "cell": f, "title": "Model input ×%d" % f,
                      "tip": "coarse target as %s sees it: %.1f m cells" % (who, f * C.VOXEL_M),
                      "quads": classified_quads(cf, ct)})
    bb = (F | T).bbox()
    zones = [{"name": zn, "box": [L["zones"][zn][0], L["zones"][zn][1], L["edit_y"][0], L["edit_y"][1],
                                  L["edit_z"][0], L["edit_z"][1]],
              "assigned": m["intervention"]["assignment"][zn]} for zn in ("A", "B")]
    data = {
        "shape": list(case.shape), "voxel_m": C.VOXEL_M, "origin_m": m["grid_origin_m"],
        "center": [(bb[0] + bb[1]) / 2.0, (bb[2] + bb[3]) / 2.0, (bb[4] + bb[5]) / 2.0],
        "radius": max(bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4]),
        "local_origin_cells": [L["gx0"], L["fy"], 0],
        "modes": modes, "zones": zones,
        "section_zone": {zn: (L["zones"][zn][0] + L["zones"][zn][1]) // 2 for zn in ("A", "B")},
        "x_range": [bb[0], bb[1]],
    }
    iv = m["intervention"]["assignment"]
    head = ("<b>%s</b> &nbsp; building %s (%s) &nbsp; variant <b>%s</b> &nbsp; zone A: <b>%s</b> &nbsp; zone B: <b>%s</b>"
            % (html.escape(case.id), html.escape(m["parent_building_id"]), html.escape(m["split"]),
               html.escape(m["variant"]), html.escape(iv["A"]), html.escape(iv["B"])))
    page = (TEMPLATE.replace("%%TITLE%%", html.escape(case.id)).replace("%%HEAD%%", head)
            .replace("%%INFO%%", info_html(case))
            .replace("%%DATA%%", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "w") as f:
        f.write(page)
    return path


TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>%%TITLE%% - 3D explorer</title>
<style>
*{box-sizing:border-box}html,body{margin:0;height:100%;font:13px -apple-system,Helvetica,Arial,sans-serif;color:#1f2328;background:#f7f6f3}
#app{display:flex;height:100vh}
#left{flex:1;display:flex;flex-direction:column;min-width:0}
#bar{padding:8px 12px;background:#fff;border-bottom:1px solid #e4e0da;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
#bar .grp{display:flex;gap:4px;align-items:center}
button{font:inherit;padding:4px 9px;border:1px solid #c9c3bb;border-radius:5px;background:#fff;cursor:pointer}
button:hover{background:#f1eee9} button.on{background:#2a9d8f;color:#fff;border-color:#2a9d8f}
#head{padding:8px 12px 0}
#hint{color:#6a6560;padding:2px 12px 6px}
#wrap{flex:1;position:relative;margin:0 12px 12px}
#gl{width:100%;height:100%;display:block;background:#fff;border:1px solid #e4e0da;border-radius:6px;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none;outline:none}
#legend{position:absolute;left:10px;bottom:10px;background:rgba(255,255,255,.9);padding:6px 8px;border-radius:5px;pointer-events:none}
#legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
#side{width:440px;overflow:auto;background:#fff;border-left:1px solid #e4e0da;padding:6px 14px 20px}
#side h3{font-size:13px;margin:16px 0 4px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #eee;padding:3px 6px;text-align:left;vertical-align:top;word-break:break-word}th{background:#f4f2ee}
pre{font-size:11px;white-space:pre-wrap}
#err{color:#b00020;font-weight:600;padding:0 12px}
</style></head><body><div id="app">
<div id="left">
 <div id="head">%%HEAD%%</div>
 <div id="bar">
  <span class="grp" id="modes"></span>
  <span class="grp"><button id="vfront">Front</button><button id="voblique">Oblique</button><button id="vside">Side</button><button id="vtop">Top</button></span>
  <span class="grp"><button id="rl" title="rotate left">&#9664;</button><button id="rr" title="rotate right">&#9654;</button><button id="ru" title="tilt up">&#9650;</button><button id="rd" title="tilt down">&#9660;</button><button id="zi" title="zoom in">+</button><button id="zo" title="zoom out">&minus;</button></span>
  <label><input type="checkbox" id="grid" checked> voxel grid</label>
  <label><input type="checkbox" id="ghost" checked> removed (ghost)</label>
  <label><input type="checkbox" id="zones" checked> edit zones</label>
  <label><input type="checkbox" id="clip"> cut at x</label>
  <input type="range" id="sx" style="width:150px"> <span id="sxv"></span>
  <button id="secA">cut zone A</button><button id="secB">cut zone B</button>
 </div>
 <div id="hint">Rotate: drag, two-finger swipe or arrow keys &middot; Zoom: pinch, &#8984;/ctrl + swipe, +/&minus; &middot; Keys 1&ndash;4 switch mode &middot; G toggles the voxel grid (one square = one voxel: 0.1 m, or the model's coarse cell)</div>
 <div id="err"></div>
 <div id="wrap"><canvas id="gl"></canvas>
  <div id="legend"><i style="background:#b9b4aa;margin-left:0"></i>unchanged<i style="background:#2a9d8f"></i>added<i style="background:#e76f51"></i>removed<i style="background:#3d5a80"></i>zone A<i style="background:#8d5fb3"></i>zone B</div>
 </div>
</div>
<div id="side">%%INFO%%</div>
</div>
<script id="scene" type="application/json">%%DATA%%</script>
<script>
"use strict";
const S=JSON.parse(document.getElementById('scene').textContent);
const COL={retained:[0.725,0.706,0.667],added:[0.165,0.616,0.561],removed:[0.906,0.435,0.318]};
function P(x,y,z){return [x-S.center[0], z-S.center[2], -(y-S.center[1])];}
function N(a,d){const n=[0,0,0];n[a]=d;return [n[0],n[2],-n[1]];}
const OTHER={0:[1,2],1:[0,2],2:[0,1]};
function buildMesh(quads,color,alpha){const pos=[],nor=[],col=[],gx=[],gc=[];
  for(const q of quads){const [a,d,p,u0,u1,v0,v1]=q,[ua,va]=OTHER[a];const cs=[[u0,v0],[u1,v0],[u1,v1],[u0,v0],[u1,v1],[u0,v1]];const n=N(a,d);
    for(const [u,v] of cs){const g=[0,0,0];g[a]=p;g[ua]=u;g[va]=v;pos.push(...P(g[0],g[1],g[2]));nor.push(...n);col.push(...color,alpha);gx.push(g[0]);gc.push(g[0],g[1],g[2]);}}
  return {pos:new Float32Array(pos),nor:new Float32Array(nor),col:new Float32Array(col),gx:new Float32Array(gx),gc:new Float32Array(gc),n:pos.length/3};}
function boxLines(b,color){const [x0,x1,y0,y1,z0,z1]=b,c=[[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]];
  const e=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]],pos=[],col=[],nor=[],gx=[];
  for(const [i,j] of e){for(const k of [i,j]){pos.push(...P(...c[k]));col.push(...color,1);nor.push(0,0,0);gx.push(-1e9);}}
  return {pos:new Float32Array(pos),nor:new Float32Array(nor),col:new Float32Array(col),gx:new Float32Array(gx),gc:new Float32Array(pos.length),n:pos.length/3};}
const cv=document.getElementById('gl');const gl=cv.getContext('webgl',{antialias:true});
if(!gl)document.getElementById('err').textContent='WebGL is not available in this browser.';
const VS=`attribute vec3 p;attribute vec3 n;attribute vec4 c;attribute float gx;attribute vec3 gc;uniform mat4 M;varying vec3 vn;varying vec4 vc;varying float vg;varying vec3 vp;varying vec3 vgc;
void main(){gl_Position=M*vec4(p,1.0);vn=n;vc=c;vg=gx;vp=p;vgc=gc;}`;
const FS=`#extension GL_OES_standard_derivatives : enable
precision highp float;varying vec3 vn;varying vec4 vc;varying float vg;varying vec3 vp;varying vec3 vgc;uniform float clipOn;uniform float clipX;uniform vec3 eye;uniform float cell;uniform float gridOn;
void main(){if(clipOn>0.5&&vg>clipX+0.001)discard;if(length(vn)<0.5){gl_FragColor=vc;return;}
 vec3 L1=normalize(vec3(0.45,0.8,0.35));vec3 V=normalize(eye-vp);
 if(dot(vn,V)<0.0){gl_FragColor=vec4(0.25,0.25,0.28,vc.a);return;}
 float s=0.38+0.27*max(dot(vn,L1),0.0)+0.38*max(dot(vn,V),0.0);vec3 rgb=vc.rgb*s;
 if(gridOn>0.5){vec3 q=vgc/cell;vec3 w=fwidth(q);vec3 d=abs(fract(q-0.5)-0.5);float line=0.0;
  for(int i=0;i<3;i++){float wi=w[i];if(wi>1e-5&&wi<0.6){line=max(line,1.0-smoothstep(0.0,wi*1.2,d[i]));}}
  rgb=mix(rgb,rgb*0.55,line);}
 gl_FragColor=vec4(rgb,vc.a);}`;
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o;}
let prog,loc={};
function upload(m){const b={n:m.n};for(const k of ['pos','nor','col','gx','gc']){b[k]=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b[k]);gl.bufferData(gl.ARRAY_BUFFER,m[k],gl.STATIC_DRAW);}return b;}
function bind(b){const sizes={pos:3,nor:3,col:4,gx:1,gc:3},names={pos:'p',nor:'n',col:'c',gx:'gx',gc:'gc'};
  for(const k in sizes){gl.bindBuffer(gl.ARRAY_BUFFER,b[k]);gl.enableVertexAttribArray(loc[names[k]]);gl.vertexAttribPointer(loc[names[k]],sizes[k],gl.FLOAT,false,0,0);}}
function persp(f,a,n,fa){const t=1/Math.tan(f/2);return [t/a,0,0,0,0,t,0,0,0,0,(fa+n)/(n-fa),-1,0,0,2*fa*n/(n-fa),0];}
function mul(a,b){const o=new Array(16).fill(0);for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)o[j*4+i]+=a[k*4+i]*b[j*4+k];return o;}
function sub(a,b){return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];}function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}function norm(a){const l=Math.hypot(...a);return [a[0]/l,a[1]/l,a[2]/l];}
function lookAt(e,t,u){const z=norm(sub(e,t)),x=norm(cross(u,z)),y=cross(z,x);return [x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,e),-dot(y,e),-dot(z,e),1];}
const cam={yaw:0,pitch:0,dist:0};let mode=0,meshes=[],zoneB=null,axesB=null,secX=S.section_zone.A;
function resetCam(k){cam.dist=S.radius*2.3;const v={front:[0,0.05],oblique:[-0.65,0.38],side:[-1.5708,0.05],top:[0,1.45]}[k||'oblique'];cam.yaw=v[0];cam.pitch=v[1];draw();}
function draw(){if(!gl||!prog)return;const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
  if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);}
  gl.viewport(0,0,cv.width,cv.height);gl.clearColor(1,1,1,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const eye=[cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw),cam.dist*Math.sin(cam.pitch),-cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw)];
  const M=mul(persp(0.75,cv.width/cv.height,1,4000),lookAt(eye,[0,0,0],[0,1,0]));
  gl.useProgram(prog);gl.uniformMatrix4fv(loc.M,false,new Float32Array(M));gl.uniform3fv(loc.eye,eye);
  gl.uniform1f(loc.clipOn,document.getElementById('clip').checked?1:0);gl.uniform1f(loc.clipX,secX+0.5);
  gl.uniform1f(loc.cell,S.modes[mode].cell);gl.uniform1f(loc.gridOn,document.getElementById('grid').checked?1:0);
  gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.depthMask(true);
  const m=meshes[mode];for(const b of m.solid){if(b.n){bind(b);gl.drawArrays(gl.TRIANGLES,0,b.n);}}
  bind(axesB);gl.drawArrays(gl.LINES,0,axesB.n);
  if(document.getElementById('zones').checked){bind(zoneB);gl.drawArrays(gl.LINES,0,zoneB.n);}
  if(document.getElementById('ghost').checked&&m.ghost.n){gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);bind(m.ghost);gl.drawArrays(gl.TRIANGLES,0,m.ghost.n);gl.depthMask(true);}
}
function setMode(i){mode=i;document.querySelectorAll('#modes button').forEach((b,j)=>b.classList.toggle('on',j===i));draw();}
function setSec(x){secX=x;const sx=document.getElementById('sx');sx.value=x;document.getElementById('sxv').textContent=x+' ('+(S.origin_m[0]+(x+0.5)*S.voxel_m).toFixed(2)+' m)';draw();}
try{
  if(!gl.getExtension('OES_standard_derivatives'))throw 'this browser lacks OES_standard_derivatives (voxel grid)';
  prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(prog);
  for(const a of ['p','n','c','gx','gc'])loc[a]=gl.getAttribLocation(prog,a);for(const u of ['M','clipOn','clipX','eye','cell','gridOn'])loc[u]=gl.getUniformLocation(prog,u);
  const mb=document.getElementById('modes');
  S.modes.forEach((md,i)=>{meshes.push({solid:[upload(buildMesh(md.quads.retained,COL.retained,1)),upload(buildMesh(md.quads.added,COL.added,1))],ghost:upload(buildMesh(md.quads.removed,COL.removed,0.35))});
    const b=document.createElement('button');b.textContent=(i+1)+' '+md.title;b.title=md.tip;b.onclick=()=>setMode(i);mb.appendChild(b);});
  const cat=(ms)=>{const o={n:0};for(const k of ['pos','nor','col','gx']){const tot=ms.reduce((s,m)=>s+m[k].length,0);o[k]=new Float32Array(tot);let off=0;for(const m of ms){o[k].set(m[k],off);off+=m[k].length;}}o.n=ms.reduce((s,m)=>s+m.n,0);return o;};
  zoneB=upload(cat(S.zones.map(z=>boxLines(z.box,z.name==='A'?[0.24,0.35,0.5]:[0.55,0.37,0.7]))));
  const o=S.local_origin_cells,Lx=20,ax=[];
  for(const [d,c] of [[[Lx,0,0],[0.85,0.1,0.1]],[[0,Lx,0],[0.1,0.6,0.1]],[[0,0,Lx],[0.1,0.2,0.85]]]){
    ax.push({pos:new Float32Array([...P(o[0],o[1],o[2]),...P(o[0]+d[0],o[1]+d[1],o[2]+d[2])]),nor:new Float32Array(6),col:new Float32Array([...c,1,...c,1]),gx:new Float32Array([-1e9,-1e9]),n:2});}
  axesB=upload(cat(ax));
  const rot=(dx,dy)=>{cam.yaw-=dx;cam.pitch=Math.max(-1.5,Math.min(1.5,cam.pitch+dy));draw();};
  const zoom=(f)=>{cam.dist=Math.max(20,Math.min(2000,cam.dist*f));draw();};
  let drag=null;
  cv.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();drag=[e.clientX,e.clientY];try{cv.setPointerCapture(e.pointerId);}catch(_){}cv.style.cursor='grabbing';cv.focus();});
  cv.addEventListener('pointermove',e=>{if(!drag)return;e.preventDefault();rot((e.clientX-drag[0])*0.008,(e.clientY-drag[1])*0.008);drag=[e.clientX,e.clientY];});
  const end=()=>{drag=null;cv.style.cursor='grab';};
  cv.addEventListener('pointerup',end);cv.addEventListener('pointercancel',end);cv.addEventListener('lostpointercapture',end);
  cv.addEventListener('wheel',e=>{e.preventDefault();const k=e.deltaMode===1?16:1;
    if(e.ctrlKey||e.metaKey)zoom(Math.exp(e.deltaY*k*0.01));else if(e.shiftKey)zoom(Math.exp(e.deltaY*k*0.002));else rot(e.deltaX*k*0.006,-e.deltaY*k*0.004);},{passive:false});
  let g0=1;cv.addEventListener('gesturestart',e=>{e.preventDefault();g0=e.scale;});cv.addEventListener('gesturechange',e=>{e.preventDefault();zoom(g0/e.scale);g0=e.scale;});
  cv.tabIndex=0;
  window.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;const a={ArrowLeft:[0.1,0],ArrowRight:[-0.1,0],ArrowUp:[0,0.1],ArrowDown:[0,-0.1]}[e.key];
    if(a){e.preventDefault();rot(a[0],a[1]);}else if(e.key==='+'||e.key==='=')zoom(0.85);else if(e.key==='-')zoom(1.18);
    else if(/^[1-9]$/.test(e.key)&&+e.key<=S.modes.length)setMode(+e.key-1);
    else if(e.key==='g'||e.key==='G'){const g=document.getElementById('grid');g.checked=!g.checked;draw();}});
  document.getElementById('rl').onclick=()=>rot(0.26,0);document.getElementById('rr').onclick=()=>rot(-0.26,0);
  document.getElementById('ru').onclick=()=>rot(0,0.2);document.getElementById('rd').onclick=()=>rot(0,-0.2);
  document.getElementById('zi').onclick=()=>zoom(0.8);document.getElementById('zo').onclick=()=>zoom(1.25);
  for(const v of ['front','oblique','side','top'])document.getElementById('v'+v).onclick=()=>resetCam(v);
  for(const id of ['grid','ghost','zones','clip'])document.getElementById(id).onchange=draw;
  const sx=document.getElementById('sx');sx.min=S.x_range[0];sx.max=S.x_range[1]-1;sx.oninput=()=>setSec(+sx.value);
  document.getElementById('secA').onclick=()=>{document.getElementById('clip').checked=true;setSec(S.section_zone.A);};
  document.getElementById('secB').onclick=()=>{document.getElementById('clip').checked=true;setSec(S.section_zone.B);};
  window.addEventListener('resize',draw);
  setMode(0);setSec(secX);resetCam('oblique');
  window.__explorerReady={modes:S.modes.length,rot,zoom,setMode};
}catch(e){document.getElementById('err').textContent='Viewer error: '+e;console.error(e);}
</script></body></html>
"""
