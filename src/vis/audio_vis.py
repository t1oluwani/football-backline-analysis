"""Audio visualizers for Streamlit (src/vis/audio_vis.py).

Four interchangeable, click-to-play components. Every function has the same
signature, so you can swap one for another with a one-line change:

    voice_orb(audio_bytes, color="#2ddc8c", height=340)
    radial_waveform(...)
    pulse_ring(...)
    circular_eq(...)

Each one embeds the audio as base64, runs it through a Web Audio analyser, and
draws on a canvas at 60 fps. Click the visual to play/pause, click the thin
bar to seek. Browsers block autoplay, so the first play needs a click.

No Python dependencies beyond Streamlit. `VISUALS` maps display names to the
functions, handy for a selectbox while you compare looks.
"""
import base64

import streamlit.components.v1 as components


# ---------------------------------------------------------------- shared shell
# Placeholders (__AUDIO__, __DRAW__, __C__, __CH__) are swapped in with str.replace,
# so the JS below can use normal braces and ${} without escaping.
_SHELL = """
<style>
  html, body { margin:0; background:transparent; font-family:system-ui,sans-serif; color:#cfd6e4; }
  .wrap { display:flex; flex-direction:column; align-items:center; gap:10px; }
  canvas { width:100%; height:__CH__px; display:block; cursor:pointer; }
  #bar { width:min(260px,70%); height:4px; background:rgba(255,255,255,.12);
         border-radius:2px; cursor:pointer; }
  #fill { height:100%; width:0%; background:rgba(__C__,1); border-radius:2px; }
  #label { font-size:13px; opacity:.75; }
</style>
<div class="wrap">
  <canvas id="cv"></canvas>
  <div id="bar"><div id="fill"></div></div>
  <div id="label">Tap to hear your coach</div>
</div>
<audio id="a" src="data:audio/mpeg;base64,__AUDIO__"></audio>
<script>
  const C = "__C__";
  const a = document.getElementById('a'), cv = document.getElementById('cv'),
        g = cv.getContext('2d'), fill = document.getElementById('fill'),
        bar = document.getElementById('bar'), label = document.getElementById('label');
  let actx, analyser;
  const f = new Uint8Array(128), td = new Uint8Array(256);
  const S = { lvl:0, bass:0, playing:false };      // shared state; visuals may add their own keys

  function setup() {
    if (actx) return;
    actx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = actx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.8;
    actx.createMediaElementSource(a).connect(analyser);
    analyser.connect(actx.destination);
  }
  const fmt = s => Math.floor(s/60) + ':' + String(Math.floor(s%60)).padStart(2,'0');

  async function toggle() {
    setup();
    await actx.resume();
    a.paused ? a.play() : a.pause();
  }
  cv.onclick = toggle;
  bar.onclick = e => {
    if (!a.duration) return;
    const r = bar.getBoundingClientRect();
    a.currentTime = ((e.clientX - r.left) / r.width) * a.duration;
  };
  a.onended = () => { label.textContent = 'Tap to replay'; };

  // ---- the visual: (g, W, H, f, td, S, t, C) ----
  function draw(g, W, H, f, td, S, t, C) {
    __DRAW__
  }

  function frame(ts) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W*dpr) || cv.height !== Math.round(H*dpr)) {
      cv.width = Math.round(W*dpr); cv.height = Math.round(H*dpr);
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);

    if (analyser) {
      analyser.getByteFrequencyData(f);
      analyser.getByteTimeDomainData(td);
    } else { f.fill(0); td.fill(128); }

    let sum = 0, bsum = 0;
    for (let i = 0; i < 64; i++) { sum += f[i]; if (i < 8) bsum += f[i]; }
    const lvlT = Math.min(1, (sum/64/255) * 2.2), bassT = Math.min(1, (bsum/8/255) * 1.6);
    S.lvl  += (lvlT  - S.lvl)  * 0.25;
    S.bass += (bassT - S.bass) * 0.35;
    S.playing = !a.paused;

    g.save(); draw(g, W, H, f, td, S, ts/1000, C); g.restore();

    if (a.paused) {                                  // play glyph
      const s = Math.min(W, H) * 0.06;
      g.fillStyle = 'rgba(255,255,255,.92)';
      g.beginPath();
      g.moveTo(W/2 - s*0.6, H/2 - s); g.lineTo(W/2 - s*0.6, H/2 + s); g.lineTo(W/2 + s, H/2);
      g.fill();
    }
    if (a.duration) {
      fill.style.width = (a.currentTime / a.duration * 100) + '%';
      if (!a.paused || a.currentTime > 0 && !a.ended) label.textContent = fmt(a.currentTime) + ' / ' + fmt(a.duration);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
</script>
"""


# ---------------------------------------------------------------- visuals (JS draw bodies)
_ORB_JS = """
  const cx = W/2, cy = H/2, m = Math.min(W, H), base = m * 0.24;
  const r0 = base * (1 + S.lvl * 0.35);

  for (let k = 3; k >= 1; k--) {                     // soft halos
    g.beginPath();
    g.arc(cx, cy, r0 * (1 + k*0.2 + S.bass*0.2), 0, 6.2832);
    g.fillStyle = `rgba(${C},${0.05*(4-k) + S.lvl*0.07})`;
    g.fill();
  }

  const N = 72, half = N/2;
  g.beginPath();
  for (let i = 0; i <= N; i++) {                     // mirrored so the blob closes cleanly
    const th = i/N * 6.2832, idx = i < half ? i : N - i;
    const bin = f[Math.floor(idx/half * 40)] / 255;
    const wob = 0.05*Math.sin(th*3 + t*1.4) + 0.04*Math.sin(th*5 - t*1.9);
    const r = r0 * (1 + wob) + bin * base * 0.4;
    const x = cx + Math.cos(th) * r, y = cy + Math.sin(th) * r;
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.closePath();
  const grad = g.createRadialGradient(cx - r0*0.3, cy - r0*0.35, r0*0.1, cx, cy, r0*1.25);
  grad.addColorStop(0,    'rgba(255,255,255,0.85)');
  grad.addColorStop(0.35, `rgba(${C},0.95)`);
  grad.addColorStop(1,    `rgba(${C},0.5)`);
  g.shadowColor = `rgba(${C},0.8)`;
  g.shadowBlur = 30 + S.lvl * 60;
  g.fillStyle = grad;
  g.fill();
"""

_RADIAL_WAVE_JS = """
  const cx = W/2, cy = H/2, m = Math.min(W, H), R = m * 0.27, amp = m * 0.17;
  const N = 160, quiet = 1 - Math.min(1, S.lvl * 5);

  function ring(scale, alpha, lw, phase) {
    g.beginPath();
    for (let i = 0; i <= N; i++) {
      const idx = i <= N/2 ? i : N - i;               // mirror => seamless loop
      const v = (td[Math.min(255, idx * 3)] - 128) / 128;
      const idle = 0.05 * Math.sin(idx*0.3 + t*2 + phase) * quiet;
      const th = i/N * 6.2832 - 1.5708;
      const r = R + (v + idle) * amp * scale + S.bass * 8;
      const x = cx + Math.cos(th) * r, y = cy + Math.sin(th) * r;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.closePath();
    g.strokeStyle = `rgba(${C},${alpha})`;
    g.lineWidth = lw;
    g.stroke();
  }

  g.lineJoin = 'round';
  g.shadowColor = `rgba(${C},0.9)`;
  g.shadowBlur = 14 + S.lvl * 30;
  ring(1.0,  0.95, 2.5, 0);
  ring(0.65, 0.5,  1.5, 1.7);
  ring(1.45, 0.25, 1.2, 3.1);
"""

_PULSE_JS = """
  const cx = W/2, cy = H/2, m = Math.min(W, H);
  const R = m * 0.16 * (1 + S.bass * 0.45);
  S.pulses = S.pulses || []; S.avg = S.avg || 0; S.last = S.last || 0;

  const onBeat = S.playing && S.bass > 0.12 && S.bass > S.avg * 1.2 && t - S.last > 0.18;
  const idle   = !S.playing && t - S.last > 2.2;     // slow heartbeat while paused
  if (onBeat || idle) { S.pulses.push({ r: R, a: onBeat ? 0.75 : 0.35 }); S.last = t; }
  S.avg = S.avg * 0.95 + S.bass * 0.05;

  S.pulses = S.pulses.filter(p => p.a > 0.02 && p.r < m * 0.5);
  for (const p of S.pulses) {
    p.r += 1.2 + S.lvl * 3; p.a *= 0.97;
    g.beginPath(); g.arc(cx, cy, p.r, 0, 6.2832);
    g.strokeStyle = `rgba(${C},${p.a})`; g.lineWidth = 2; g.stroke();
  }

  g.beginPath(); g.arc(cx, cy, R, 0, 6.2832);        // core
  g.fillStyle = `rgba(${C},${0.12 + S.lvl*0.25})`; g.fill();
  g.shadowColor = `rgba(${C},0.9)`; g.shadowBlur = 20 + S.lvl * 50;
  g.strokeStyle = `rgba(${C},1)`; g.lineWidth = 3 + S.bass * 8; g.stroke();
"""

_EQ_JS = """
  const cx = W/2, cy = H/2, m = Math.min(W, H);
  const R = m * 0.2, maxLen = m * 0.22, N = 64, half = N/2;

  g.lineCap = 'round'; g.lineWidth = 4;
  g.shadowColor = `rgba(${C},0.7)`; g.shadowBlur = 10 + S.lvl * 16;
  for (let i = 0; i < N; i++) {
    const idx = i < half ? i : N - 1 - i;             // mirrored left/right
    const v = Math.pow(f[Math.floor(idx/half * 48)] / 255, 1.2);
    const rest = S.playing ? 0 : 0.05 + 0.04 * Math.sin(t*2 + i*0.4);
    const len = 4 + (v + rest) * maxLen;
    const th = i/N * 6.2832 - 1.5708, c = Math.cos(th), s = Math.sin(th);
    g.strokeStyle = `rgba(${C},${0.4 + v*0.6})`;
    g.beginPath();
    g.moveTo(cx + c*R, cy + s*R);
    g.lineTo(cx + c*(R+len), cy + s*(R+len));
    g.stroke();
  }
  g.shadowBlur = 0; g.lineWidth = 1.5;
  g.strokeStyle = `rgba(${C},0.35)`;
  g.beginPath(); g.arc(cx, cy, R - 8, 0, 6.2832); g.stroke();
"""


# ---------------------------------------------------------------- python API
def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def _render(audio_bytes, draw_js, color, height):
    html = (_SHELL
            .replace("__AUDIO__", base64.b64encode(audio_bytes).decode())
            .replace("__DRAW__", draw_js)
            .replace("__C__", _rgb(color))
            .replace("__CH__", str(max(120, height - 55))))
    components.html(html, height=height)


def voice_orb(audio_bytes, color="#2ddc8c", height=340):
    """Glowing blob that breathes at rest and ripples with the voice."""
    _render(audio_bytes, _ORB_JS, color, height)


def radial_waveform(audio_bytes, color="#2ddc8c", height=340):
    """Live waveform wrapped into a circle (three layered rings)."""
    _render(audio_bytes, _RADIAL_WAVE_JS, color, height)


def pulse_ring(audio_bytes, color="#2ddc8c", height=340):
    """Core ring that throbs on the beat and sends out expanding ripples."""
    _render(audio_bytes, _PULSE_JS, color, height)


def circular_eq(audio_bytes, color="#2ddc8c", height=340):
    """Frequency bars radiating from a circle, mirrored left/right."""
    _render(audio_bytes, _EQ_JS, color, height)


VISUALS = {
    "Voice orb": voice_orb,
    "Radial waveform": radial_waveform,
    "Pulse ring": pulse_ring,
    "Circular EQ": circular_eq,
}