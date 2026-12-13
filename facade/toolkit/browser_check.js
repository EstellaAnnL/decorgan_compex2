// Browser check for one CompEx2 viewer page. Paste into the page's console (or run via a
// browser automation tool) after opening a viewer.html; it returns a JSON-able result.
// It exercises the camera and section controls and verifies that the rendered sections
// agree cell-for-cell with the grids embedded in the page and that WebGL drew geometry.
(async () => {
  for (let i = 0; i < 200 && !window.__viewerReady; i++) await new Promise(r => setTimeout(r, 50));
  // sections.<zone>.panels rows: [role, retained, added, removed, mismatched_pixels] for the section at the zone centre
  const res = { ready: !!window.__viewerReady, error: document.getElementById('err').textContent, sections: {}, webgl: {} };
  if (!res.ready) { res.pass = false; return res; }
  const classify = (s, v) => (s && v) ? 'retained' : (v ? 'added' : (s ? 'removed' : 'air'));
  const rgb = { retained: [185, 180, 170], added: [42, 157, 143], removed: [244, 186, 168], air: [255, 255, 255] };
  let ok = true;
  for (const zone of ['A', 'B']) {
    document.getElementById('sec' + zone).click();
    const x = S.section_zone[zone];
    const per = [];
    for (let i = 0; i < S.panels.length; i++) {
      const g = secCanvases[i].getContext('2d').getImageData(0, 0, NY, NZ).data;
      const counts = { retained: 0, added: 0, removed: 0, air: 0 }, bad = { n: 0 };
      for (let z = 0; z < NZ; z++) for (let y = 0; y < NY; y++) {
        const cls = classify(bit(srcBits, x, y, z), bit(panelBits[i], x, y, z));
        counts[cls]++;
        const k = ((NZ - 1 - z) * NY + y) * 4, want = rgb[cls];
        const isEdge = bit(editBits, x, y, z) && g[k] === 61 && g[k + 1] === 90 && g[k + 2] === 128;
        if (!isEdge && (g[k] !== want[0] || g[k + 1] !== want[1] || g[k + 2] !== want[2])) bad.n++;
      }
      per.push([S.panels[i].role, counts.retained, counts.added, counts.removed, bad.n]);
      if (bad.n) ok = false;
    }
    res.sections[zone] = { x, panels: per };
  }
  const gl = document.getElementById('gl').getContext('webgl');
  for (const v of ['front', 'oblique', 'side', 'top']) {
    document.getElementById('v' + v).click();
    draw();
    const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, px = new Uint8Array(4);
    let nonwhite = 0, samples = 0;
    for (let i = 0; i < 40; i++) for (let j = 0; j < 40; j++) {
      gl.readPixels(Math.floor((i + 0.5) * W / 40), Math.floor((j + 0.5) * H / 40), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      samples++; if (px[0] < 245 || px[1] < 245 || px[2] < 245) nonwhite++;
    }
    const err = gl.getError();
    res.webgl[v] = +(nonwhite / samples).toFixed(3);
    if (nonwhite === 0 || err !== 0) ok = false;
  }
  document.getElementById('clip').click(); draw(); res.clip_toggle = gl.getError() === 0; document.getElementById('clip').click(); draw();
  // interaction: each input must change the rendered image
  const cv = document.getElementById('gl');
  const snap = () => { draw(); const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, px = new Uint8Array(4); let s = '';
    for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) { gl.readPixels(Math.floor((i + 0.5) * W / 24), Math.floor((j + 0.5) * H / 24), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); s += px[0] + ','; } return s; };
  const r = cv.getBoundingClientRect(), cx = r.left + r.width / 4, cy = r.top + r.height / 4;
  const inputs = {
    drag: () => { const o = { bubbles: true, cancelable: true, pointerId: 1, button: 0, buttons: 1, pointerType: 'mouse' };
      cv.dispatchEvent(new PointerEvent('pointerdown', { ...o, clientX: cx, clientY: cy }));
      cv.dispatchEvent(new PointerEvent('pointermove', { ...o, clientX: cx + 80, clientY: cy + 20 }));
      cv.dispatchEvent(new PointerEvent('pointerup', { ...o, buttons: 0, clientX: cx + 80, clientY: cy + 20 })); },
    swipe: () => cv.dispatchEvent(new WheelEvent('wheel', { deltaX: 60, bubbles: true, cancelable: true })),
    pinch: () => cv.dispatchEvent(new WheelEvent('wheel', { deltaY: -20, ctrlKey: true, bubbles: true, cancelable: true })),
    arrow_key: () => cv.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })),
    rotate_button: () => document.getElementById('rr').click(),
    zoom_button: () => document.getElementById('zi').click(),
  };
  res.interaction = {};
  for (const [k, f] of Object.entries(inputs)) { document.getElementById('reset').click(); const a = snap(); f(); res.interaction[k] = snap() !== a; if (!res.interaction[k]) ok = false; }
  document.getElementById('reset').click();
  res.panels = window.__viewerReady.panels;
  res.quads = window.__viewerReady.quads;
  res.pass = ok && !res.error && res.panels.length === 4 && res.clip_toggle;
  return res;
})()
