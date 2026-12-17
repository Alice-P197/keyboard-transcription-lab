(() => {
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const SR = 16000;
const KEYS = [...'abcdefghijklmnopqrstuvwxyz', ' '];
const LS_PROFILE = 'keyscribe_profile_v2';
const FEAT_VER = 2;
const SHIFTS_MS = [-1.5, 0, 1.5];

const dispKey = k => (k === ' ' ? '␣' : String(k).toUpperCase());
const normLabel = k => (k === ' ' || k === '_' ? ' ' : String(k).toLowerCase());

const state = {
  audio: null,
  env: null, hopSec: 0.002,
  events: [],
  params: { sens: 3.0, minDist: 45, prom: 0.35 },
  mode: 'classify',
  profile: null,
  clusterInfo: null,
  transcripts: null,
  ref: { pinyin: '', chinese: '', timed: null },
  lastCompare: null,
  selectedEvent: -1,
  play: { ctx: null, src: null, startAt: 0, offset: 0, playing: false, raf: 0, timers: [] },
};

/* ---------------- Utilities ---------------- */
function toast(msg, ms = 2200) {
  const el = $('#toast'); if (!el) return;
  el.textContent = msg; el.classList.add('show');
  clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove('show'), ms);
}
function downloadBlob(name, bytes, type) {
  const blob = new Blob([bytes], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
}
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function percentile(arr, p) {
  if (!arr.length) return 0;
  const a = Array.from(arr).sort((x, y) => x - y);
  const idx = clamp((a.length - 1) * (p / 100), 0, a.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return a[lo] + (a[hi] - a[lo]) * (idx - lo);
}
function fmtTime(t) { return (t < 10 ? '0' : '') + t.toFixed(2); }

/* ---------------- Resample / audio decode ---------------- */
function resampleTo16k(samples, sr) {
  if (Math.abs(sr - SR) < 1) return samples instanceof Float32Array ? samples : Float32Array.from(samples);
  let src = samples;
  const ratio = sr / SR;
  if (ratio > 1.2) {
    const k = Math.max(1, Math.round(ratio));
    if (k >= 2) {
      const n = src.length; const tmp = new Float32Array(n);
      let acc = 0; const win = k;
      for (let i = 0; i < n; i++) {
        acc += src[i];
        if (i >= win) acc -= src[i - win];
        tmp[i] = acc / Math.min(i + 1, win);
      }
      src = tmp;
    }
  }
  const outLen = Math.floor(src.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio; const i0 = Math.floor(pos); const frac = pos - i0;
    const a = src[i0] || 0; const b = src[i0 + 1] || a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}
function decodeBase64PCM16(b64, sr = 16000) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(len / 2));
  const out = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) out[i] = i16[i] / 32768;
  return { samples: out, sr };
}
async function decodeAudioDataTo16k(arrayBuffer) {
  const AC = window.AudioContext || window.webkitAudioContext;
  const ctx = new AC();
  let buf;
  try { buf = await ctx.decodeAudioData(arrayBuffer.slice(0)); }
  finally { try { await ctx.close(); } catch (e) {} }
  const ch0 = buf.getChannelData(0);
  let mono;
  if (buf.numberOfChannels > 1) {
    const ch1 = buf.getChannelData(1);
    mono = new Float32Array(ch0.length);
    for (let i = 0; i < ch0.length; i++) mono[i] = (ch0[i] + ch1[i]) * 0.5;
  } else mono = ch0;
  return resampleTo16k(mono, buf.sampleRate);
}

/* ---------------- FFT & Mel feature ---------------- */
const NFFT = 256, NHOP = 16, NWIN = 64, NMELS = 24;
const hannWin = new Float64Array(NWIN);
for (let i = 0; i < NWIN; i++) hannWin[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (NWIN - 1));
const fftRev = new Uint16Array(NFFT);
const fftCos = new Float64Array(NFFT / 2);
const fftSin = new Float64Array(NFFT / 2);
for (let i = 0; i < NFFT; i++) {
  let x = i, r = 0;
  for (let b = 0; b < 8; b++) { r = (r << 1) | (x & 1); x >>= 1; }
  fftRev[i] = r;
}
for (let i = 0; i < NFFT / 2; i++) {
  fftCos[i] = Math.cos(-2 * Math.PI * i / NFFT);
  fftSin[i] = Math.sin(-2 * Math.PI * i / NFFT);
}
const fftRe = new Float64Array(NFFT);
const fftIm = new Float64Array(NFFT);
function fft256(reIn, imIn) {
  for (let i = 0; i < NFFT; i++) {
    const j = fftRev[i];
    fftRe[i] = reIn[j] || 0; fftIm[i] = imIn[j] || 0;
  }
  for (let size = 2; size <= NFFT; size <<= 1) {
    const half = size >> 1, step = NFFT / size;
    for (let i = 0; i < NFFT; i += size) {
      for (let j = 0, k = 0; j < half; j++, k += step) {
        const tr = fftCos[k] * fftRe[i + j + half] - fftSin[k] * fftIm[i + j + half];
        const ti = fftCos[k] * fftIm[i + j + half] + fftSin[k] * fftRe[i + j + half];
        fftRe[i + j + half] = fftRe[i + j] - tr; fftIm[i + j + half] = fftIm[i + j] - ti;
        fftRe[i + j] += tr; fftIm[i + j] += ti;
      }
    }
  }
  return { re: fftRe, im: fftIm };
}
const melFB = (() => {
  const fmin = 200, fmax = 7600;
  const hz2mel = f => 2595 * Math.log10(1 + f / 700);
  const mel2hz = m => 700 * (Math.pow(10, m / 2595) - 1);
  const mels = new Float64Array(NMELS + 2);
  for (let i = 0; i < NMELS + 2; i++) mels[i] = hz2mel(fmin) + (hz2mel(fmax) - hz2mel(fmin)) * i / (NMELS + 1);
  const bins = Array.from(mels, m => Math.floor((NFFT + 1) * mel2hz(m) / SR));
  const fb = new Float32Array(NMELS * (NFFT / 2 + 1));
  for (let m = 1; m <= NMELS; m++) {
    let l = bins[m - 1], c = Math.max(bins[m], l + 1), r = Math.max(bins[m + 1], c + 1);
    for (let k = l; k < Math.min(c, NFFT / 2 + 1); k++) fb[(m - 1) * 129 + k] = (k - l) / (c - l);
    for (let k = c; k < Math.min(r, NFFT / 2 + 1); k++) fb[(m - 1) * 129 + k] = (r - k) / (r - c);
  }
  return fb;
})();

const WAVE_TMP = new Float32Array(NFFT);
const WIN_TMP = new Float32Array(NFFT);
function computeFeatureVec(samples, tSec, shiftMs = 0) {
  const sr = SR;
  const start = Math.round((tSec + shiftMs / 1000 - 0.003) * sr);
  const segLen = 496;
  const seg = new Float32Array(segLen);
  for (let i = 0; i < segLen; i++) {
    const idx = start + i;
    seg[i] = (idx >= 0 && idx < samples.length) ? samples[idx] : 0;
  }
  const nFrames = Math.floor((segLen - NWIN) / NHOP) + 1;
  const mean = new Float64Array(NMELS), early = new Float64Array(NMELS), late = new Float64Array(NMELS);
  const nEarly = Math.min(8, nFrames), nLate = Math.min(8, nFrames);
  const pow = new Float64Array(129);
  for (let f = 0; f < nFrames; f++) {
    const off = f * NHOP;
    for (let n = 0; n < NWIN; n++) { WAVE_TMP[n] = seg[off + n] * hannWin[n]; WIN_TMP[n] = 0; }
    for (let n = NWIN; n < NFFT; n++) { WAVE_TMP[n] = 0; WIN_TMP[n] = 0; }
    const { re, im } = fft256(WAVE_TMP, WIN_TMP);
    for (let k = 0; k <= 128; k++) pow[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < NMELS; m++) {
      let e = 0; const base = m * 129;
      for (let k = 0; k <= 128; k++) { const w = melFB[base + k]; if (w) e += w * pow[k]; }
      const val = Math.log1p(e * 200);
      mean[m] += val;
      if (f < nEarly) early[m] += val / nEarly;
      if (f >= nFrames - nLate) late[m] += val / nLate;
    }
  }
  for (let m = 0; m < NMELS; m++) mean[m] /= nFrames;
  const env = new Float64Array(24);
  let envMax = 1e-9;
  for (let i = 0; i < 24; i++) {
    const s0 = i * 16; let acc = 0;
    for (let j = 0; j < 32; j++) { const v = seg[s0 + j] || 0; acc += v * v; }
    env[i] = Math.sqrt(acc / 32); if (env[i] > envMax) envMax = env[i];
  }
  const avg = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
  const mAvg = avg(mean), eAvg = avg(early), lAvg = avg(late);
  const out = new Float32Array(96);
  let norm = 0;
  for (let m = 0; m < NMELS; m++) {
    const c0 = mean[m] - mAvg;
    const c1 = (early[m] - eAvg) * 0.5;
    const c2 = (late[m] - lAvg) * 0.5;
    out[m] = c0; out[24 + m] = c1; out[48 + m] = c2;
    const ce = (env[m] / envMax) * 0.45;
    out[72 + m] = ce;
    norm += c0 * c0 + c1 * c1 + c2 * c2 + ce * ce;
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < 96; i++) out[i] /= norm;
  return out;
}
function computeEventVecs(samples, tSec) {
  return SHIFTS_MS.map(sh => computeFeatureVec(samples, tSec, sh));
}

/* ---------------- Envelope & onset detection ---------------- */
function computeEnvelope(samples, hopMs = 2, winMs = 4) {
  const hop = Math.round(SR * hopMs / 1000), win = Math.round(SR * winMs / 1000);
  const n = Math.max(0, Math.floor((samples.length - win) / hop) + 1);
  const ps = new Float64Array(samples.length + 1);
  for (let i = 0; i < samples.length; i++) ps[i + 1] = ps[i] + samples[i] * samples[i];
  const env = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = i * hop;
    env[i] = Math.sqrt(Math.max(0, ps[a + win] - ps[a]) / win);
  }
  return { env, hop, hopSec: hop / SR };
}
function detectOnsets(samples, params = state.params) {
  const { env, hopSec } = computeEnvelope(samples);
  if (!env.length) return { env, hopSec, times: [], amps: [] };
  const floor = Math.max(1e-5, percentile(env, 20));
  const p95 = Math.max(floor, percentile(env, 95));
  const thr = Math.max(floor * (0.8 + 0.7 * params.sens), p95 * 0.09);
  const minFrames = Math.max(1, Math.round(params.minDist / (hopSec * 1000)));
  const cands = [];
  for (let i = 1; i < env.length - 1; i++) {
    if (env[i] >= thr && env[i] >= env[i - 1] && env[i] >= env[i + 1]) cands.push(i);
  }
  cands.sort((a, b) => env[b] - env[a]);
  const selected = [];
  const winFrames = Math.round(0.03 / hopSec);
  const ringFrames = Math.round(0.12 / hopSec);
  for (const i of cands) {
    if (selected.some(j => Math.abs(j - i) < minFrames)) continue;
    let sameBurst = false;
    for (const j of selected) {
      if (Math.abs(j - i) >= ringFrames) continue;
      const a = Math.min(j, i), b = Math.max(j, i);
      let valley = env[a];
      for (let k = a; k <= b; k++) if (env[k] < valley) valley = env[k];
      if (valley > 0.32 * Math.min(env[i], env[j])) { sameBurst = true; break; }
    }
    if (sameBurst) continue;
    let lo = env[i], hi = env[i];
    const a = Math.max(0, i - winFrames), b = Math.min(env.length - 1, i + winFrames);
    for (let k = a; k <= b; k++) { if (env[k] < lo) lo = env[k]; if (env[k] > hi) hi = env[k]; }
    const prom = env[i] - Math.max(lo, thr * 0.3);
    if (prom < thr * params.prom) continue;
    selected.push(i);
  }
  selected.sort((a, b) => a - b);
  return { env, hopSec, times: selected.map(i => i * hopSec), amps: selected.map(i => env[i]) };
}

/* ---------------- Audio set ---------------- */
function setAudio(samples, sr, name) {
  stopPlayback();
  const s16 = resampleTo16k(samples, sr);
  state.audio = { samples: s16, sr: SR, duration: s16.length / SR, name: name || 'audio' };
  state.events = [];
  state.clusterInfo = null;
  state.transcripts = null;
  state.selectedEvent = -1;
  $('#emptyState').hidden = true;
  $('#btnPlay').disabled = false;
  $('#seekBar').disabled = false;
  $('#timeReadout').textContent = `0.00 / ${fmtTime(state.audio.duration)}`;
  $('#seekBar').value = 0;
  runDetection();
  clearEvaluation();
  renderResultEmpty();
  renderMainWave();
  $('#btnTranscribe').disabled = !state.events.length;
  updateStats();
}
function runDetection() {
  if (!state.audio) { state.events = []; renderMainWave(); updateStats(); return; }
  const res = detectOnsets(state.audio.samples, state.params);
  state.env = res.env; state.hopSec = res.hopSec;
  state.events = res.times.map((t, i) => ({ i, time: t, amp: res.amps[i], vecs: null }));
  state.clusterInfo = null;
  state.transcripts = null;
  clearEvaluation();
  renderResultEmpty();
  renderMainWave();
  $('#btnTranscribe').disabled = !state.events.length;
  updateStats();
}
function updateStats() {
  const keysN = state.profile ? Object.keys(state.profile.keys).filter(k => state.profile.keys[k].length).length : 0;
  $('#statKeys').textContent = `${keysN}/27`;
  $('#statTaps').textContent = String(state.events.length || 0);
}

/* ---------------- Templates & profiles ---------------- */
function makeTemplate(samples, tSec) {
  const vecs = computeEventVecs(samples, tSec);
  return { v: vecs.map(v => Array.from(v, x => Math.round(x * 10000) / 10000)) };
}
function computeLOO(profile) {
  const keys = Object.keys(profile.keys).filter(k => profile.keys[k].length);
  if (!keys.length) return null;
  let correct = 0, total = 0;
  const all = [];
  keys.forEach(k => profile.keys[k].forEach((tpl, idx) => all.push({ k, idx, tpl })));
  for (const item of all) {
    let bestK = '?', bestS = -1;
    for (const k of keys) {
      for (let j = 0; j < profile.keys[k].length; j++) {
        if (k === item.k && j === item.idx) continue;
        const tpl = profile.keys[k][j];
        let s = -1;
        for (const va of item.tpl.v) for (const vb of tpl.v) {
          let d = 0; for (let z = 0; z < 96; z++) d += va[z] * vb[z];
          if (d > s) s = d;
        }
        if (s > bestS) { bestS = s; bestK = k; }
      }
    }
    total++;
    if (bestK === item.k) correct++;
  }
  return { acc: correct / total, correct, total };
}
function saveProfile() {
  if (!state.profile) { try { localStorage.removeItem(LS_PROFILE); } catch (e) {} return; }
  try { localStorage.setItem(LS_PROFILE, JSON.stringify(state.profile)); } catch (e) {}
}
function loadProfileFromStorage() {
  try {
    const raw = localStorage.getItem(LS_PROFILE);
    if (!raw) return null;
    const p = JSON.parse(raw);
    if (!p || p.version !== FEAT_VER || !p.keys) return null;
    return p;
  } catch (e) { return null; }
}
function setProfile(profile) {
  state.profile = profile;
  if (profile) {
    profile.loo = computeLOO(profile);
    saveProfile();
  }
  updateStats();
  updateSetupUI();
  renderKeyStrip();
}
function buildProfileFromLabeledAudio(samples, labels, sourceLabel) {
  let res = null;
  for (const dist of [90, 80, 100, 60]) {
    const r = detectOnsets(samples, { ...state.params, minDist: dist, prom: 0.4 });
    if (r.times.length === labels.length) { res = r; break; }
    res = r;
  }
  if (res.times.length !== labels.length) {
    return { ok: false, msg: `${res.times.length} ≠ ${labels.length}` };
  }
  const keys = {};
  for (let i = 0; i < res.times.length; i++) {
    const lab = normLabel(labels[i]);
    if (!KEYS.includes(lab)) continue;
    if (!keys[lab]) keys[lab] = [];
    keys[lab].push(makeTemplate(samples, res.times[i]));
  }
  const profile = { version: FEAT_VER, tapsPerKey: 0, created: new Date().toISOString(), keys, source: sourceLabel || '' };
  const counts = Object.values(keys).map(a => a.length);
  profile.tapsPerKey = counts.length ? Math.round(counts.reduce((a, b) => a + b, 0) / counts.length) : 0;
  setProfile(profile);
  return { ok: true, count: res.times.length, profile };
}

/* ---------------- Classification / clustering ---------------- */
function ensureEventVecs(ev) {
  if (ev.vecs) return ev.vecs;
  ev.vecs = computeEventVecs(state.audio.samples, ev.time);
  return ev.vecs;
}
function classifyEvents() {
  const p = state.profile;
  const keys = p ? Object.keys(p.keys).filter(k => p.keys[k].length) : [];
  if (!keys.length) return null;
  const results = [];
  const T = 0.05;
  for (const ev of state.events) {
    const vecs = ensureEventVecs(ev);
    const scores = keys.map(k => {
      let best = -1;
      for (const tpl of p.keys[k]) {
        for (let a = 0; a < vecs.length; a++) for (let b = 0; b < tpl.v.length; b++) {
          const A = vecs[a], B = tpl.v[b];
          let d = 0; for (let z = 0; z < 96; z++) d += A[z] * B[z];
          if (d > best) best = d;
        }
      }
      return { k, s: best };
    });
    scores.sort((a, b) => b.s - a.s);
    const top = scores[0];
    let sum = 0;
    for (const sc of scores) sum += Math.exp((sc.s - top.s) / T);
    results.push({ key: top.k, score: top.s, conf: 1 / sum, top3: scores.slice(0, 3), manual: null, time: ev.time });
  }
  return results;
}
function runTranscribe() {
  if (!state.audio || !state.events.length) { toast('无音频'); return; }
  if (state.mode === 'cluster' || !state.profile) {
    if (!state.profile && state.mode === 'classify') setMode('cluster');
    state.clusterInfo = clusterEvents(parseFloat($('#sldCluster').value) / 100);
    state.transcripts = null;
    renderClusterResult();
    $('#resultCount').textContent = `${state.events.length} · ${state.clusterInfo.clusters.length}类`;
    return;
  }
  const res = classifyEvents();
  const thresh = parseFloat($('#sldThresh').value) / 100;
  state.transcripts = res.map(r => ({ ...r, pred: r.score >= thresh ? r.key : '?' }));
  renderClassifyResult(thresh);
}
function clusterEvents(threshold) {
  const clusters = [];
  const seq = [];
  for (const ev of state.events) {
    const v = ensureEventVecs(ev)[1];
    let bestC = -1, bestS = -1;
    clusters.forEach((c, idx) => {
      let s = 0; for (let z = 0; z < 96; z++) s += c.proto[z] * v[z];
      if (s > bestS) { bestS = s; bestC = idx; }
    });
    let ci;
    if (bestS >= threshold) {
      ci = bestC; const c = clusters[ci]; c.events.push(ev);
      if (c.n < 50) { for (let z = 0; z < 96; z++) c.sum[z] += v[z]; c.n++; renormalizeProto(c); }
    } else {
      const sum = new Float64Array(96); for (let z = 0; z < 96; z++) sum[z] = v[z];
      ci = clusters.length;
      clusters.push({ sum, n: 1, proto: new Float64Array(96), events: [ev] });
      renormalizeProto(clusters[ci]);
    }
    ev.cluster = ci;
    seq.push(ci);
  }
  return { clusters, seq };
}
function renormalizeProto(c) {
  let norm = 0; for (let z = 0; z < 96; z++) { c.proto[z] = c.sum[z] / c.n; norm += c.proto[z] * c.proto[z]; }
  norm = Math.sqrt(norm) || 1;
  for (let z = 0; z < 96; z++) c.proto[z] /= norm;
}
function clusterLabel(i) {
  if (i < 26) return String.fromCharCode(65 + i);
  if (i < 52) return String.fromCharCode(97 + i - 26);
  return '#' + (i - 51);
}

/* ---------------- Pinyin ---------------- */
let pyMap = null, pyLens = [], pyTotal = 60075045, charPyMap = null;
function initPinyinDict() {
  if (!window.PY_WORDS) return;
  pyTotal = window.PY_TOTAL_FREQ || pyTotal;
  pyMap = new Map(); charPyMap = new Map();
  const lenSet = new Set();
  for (const [py, word, freq] of window.PY_WORDS) {
    if (!py) continue;
    let arr = pyMap.get(py);
    if (!arr) { arr = []; pyMap.set(py, arr); lenSet.add(py.length); }
    arr.push([word, freq]);
    if (word.length === 1 && !charPyMap.has(word)) charPyMap.set(word, py);
  }
  for (const [, arr] of pyMap) arr.sort((a, b) => b[1] - a[1]);
  pyLens = Array.from(lenSet).sort((a, b) => a - b);
}
function decodePinyinSegment(s) {
  const n = s.length;
  if (!n) return { text: '' };
  const LOGT = Math.log(pyTotal);
  const dp = new Float64Array(n + 1).fill(1e18);
  const back = new Array(n + 1).fill(null);
  dp[0] = 0;
  for (let i = 0; i < n; i++) {
    if (dp[i] >= 1e18) continue;
    for (const L of pyLens) {
      if (i + L > n) break;
      const sub = s.slice(i, i + L);
      const arr = pyMap.get(sub);
      if (!arr) continue;
      const lim = Math.min(arr.length, 8);
      for (let j = 0; j < lim; j++) {
        const [w, f] = arr[j];
        const cost = dp[i] + (LOGT - Math.log(f));
        if (cost < dp[i + L]) { dp[i + L] = cost; back[i + L] = { prev: i, word: w }; }
      }
    }
    const cost = dp[i] + LOGT * 3;
    if (cost < dp[i + 1]) { dp[i + 1] = cost; back[i + 1] = { prev: i, word: null, py: s[i] }; }
  }
  const tokens = []; let j = n;
  while (j > 0) {
    const b = back[j];
    if (!b) { tokens.push({ word: s.slice(0, j), py: '', unknown: true }); break; }
    tokens.push({ word: b.word, py: b.py, unknown: b.word == null });
    j = b.prev;
  }
  tokens.reverse();
  let text = '';
  for (const t of tokens) text += t.unknown ? `[${t.py}]` : t.word;
  return { text };
}
function decodePinyin(s) {
  const clean = s.replace(/[^a-z ]/gi, '').toLowerCase();
  return clean.split(' ').map(part => decodePinyinSegment(part).text).join(' ');
}
function chineseToPinyin(text) {
  if (!charPyMap) return '';
  let out = '';
  for (const ch of text) {
    if (/[a-zA-Z]/.test(ch)) { out += ch.toLowerCase(); continue; }
    if (/\s/.test(ch)) { out += ' '; continue; }
    const py = charPyMap.get(ch);
    if (py) out += py;
  }
  return out.replace(/\s+/g, ' ').trim();
}

/* ---------------- Result rendering ---------------- */
function renderResultEmpty() {
  $('#tokenWrap').innerHTML = '<div class="empty">—</div>';
  $('#outLetters').value = '';
  $('#outChinese').value = '';
  $('#resultCount').textContent = '';
}
function currentLetterString() {
  if (state.mode === 'cluster') {
    if (!state.clusterInfo) return '';
    return state.clusterInfo.seq.map(ci => clusterLabel(ci)).join('');
  }
  if (!state.transcripts) return '';
  let s = '';
  for (const t of state.transcripts) {
    const p = t.manual != null ? t.manual : t.pred;
    s += p;
  }
  return s;
}
function renderClassifyResult(thresh) {
  const wrap = $('#tokenWrap');
  const trs = state.transcripts;
  wrap.innerHTML = trs.map((t, i) => {
    const pred = t.manual != null ? t.manual : t.pred;
    const cls = t.manual != null ? 'manual' : (t.pred === '?' ? 'unk' : (t.conf < 0.6 ? 'low' : ''));
    const label = dispKey(pred);
    const cand = pred;
    const opts = ['?', ...KEYS].map(k => `<option value="${k}" ${k === cand ? 'selected' : ''}>${k === ' ' ? '␣' : k.toUpperCase()}</option>`).join('');
    return `<div class="tok ${cls}" title="${t.time.toFixed(2)}s · ${(t.conf * 100).toFixed(0)}%"><span>${label}</span><small>${(t.conf * 100).toFixed(0)}</small><select data-i="${i}" aria-label="改字">${opts}</select></div>`;
  }).join('');
  $$('select', wrap).forEach(sel => {
    sel.addEventListener('click', e => e.stopPropagation());
    sel.addEventListener('change', () => {
      const i = +sel.dataset.i; const t = state.transcripts[i];
      const v = sel.value; const base = t.score >= thresh ? t.key : '?';
      t.manual = v === base ? null : v;
      renderClassifyResult(thresh);
    });
  });
  $('#resultCount').textContent = `${trs.length} 键`;
  const letters = currentLetterString();
  $('#outLetters').value = letters;
  $('#outChinese').value = decodePinyin(letters) || '';
  if (state.ref.pinyin || state.ref.chinese) runCompare();
}
function renderClusterResult() {
  const ci = state.clusterInfo;
  $('#tokenWrap').innerHTML = ci.seq.map((c, i) => `<div class="tok cluster"><span>${clusterLabel(c)}</span><small>${state.events[i].time.toFixed(1)}</small></div>`).join('');
  $('#outLetters').value = currentLetterString();
  $('#outChinese').value = '';
  $('#resultCount').textContent = `${ci.seq.length} 键`;
}

/* ---------------- Waveform ---------------- */
function getDprCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 5 || rect.height < 5) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(rect.width * dpr), H = Math.round(rect.height * dpr);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  return { ctx, w: rect.width, h: rect.height };
}
function renderMainWave() {
  const canvas = $('#waveMain');
  const f = getDprCanvas(canvas);
  if (!f) return;
  const { ctx, w, h } = f;
  const mid = h * 0.52;
  if (!state.audio) return;
  const samples = state.audio.samples;
  const dur = state.audio.duration;
  const buckets = Math.max(200, Math.floor(w * 1.5));
  const per = samples.length / buckets;
  let maxAbs = 0.01;
  const mins = new Float32Array(buckets), maxs = new Float32Array(buckets);
  for (let b = 0; b < buckets; b++) {
    const s = Math.floor(b * per), e = Math.min(samples.length, Math.max(s + 1, Math.floor((b + 1) * per)));
    let mn = 0, mx = 0;
    for (let i = s; i < e; i++) { const v = samples[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    mins[b] = mn; maxs[b] = mx;
    const a = Math.max(Math.abs(mn), Math.abs(mx)); if (a > maxAbs) maxAbs = a;
  }
  const amp = h * 0.42 / maxAbs;
  ctx.save();
  const grad = ctx.createLinearGradient(0, mid - h * 0.42, 0, mid + h * 0.42);
  grad.addColorStop(0, '#9beef8'); grad.addColorStop(0.5, '#5cc7db'); grad.addColorStop(1, '#2b88a6');
  ctx.strokeStyle = grad; ctx.lineWidth = Math.max(1, w / buckets * 0.7);
  ctx.beginPath();
  for (let b = 0; b < buckets; b++) {
    const x = (b + 0.5) / buckets * w;
    ctx.moveTo(x, mid - maxs[b] * amp);
    ctx.lineTo(x, mid - mins[b] * amp);
  }
  ctx.stroke();
  ctx.restore();
  ctx.save(); ctx.strokeStyle = 'rgba(95,212,232,0.25)'; ctx.beginPath(); ctx.moveTo(0, mid + 0.5); ctx.lineTo(w, mid + 0.5); ctx.stroke(); ctx.restore();
  const ev = state.events;
  const dense = ev.length > 90;
  ev.forEach((e, idx) => {
    const x = e.time / dur * w;
    const sel = idx === state.selectedEvent;
    ctx.save();
    ctx.strokeStyle = sel ? 'rgba(95,212,232,0.9)' : 'rgba(243,199,123,0.3)';
    ctx.lineWidth = sel ? 1.5 : 1;
    if (!dense || sel) { ctx.beginPath(); ctx.moveTo(x, 6); ctx.lineTo(x, h - 6); ctx.stroke(); }
    ctx.fillStyle = sel ? '#5fd4e8' : '#f3c77b';
    ctx.beginPath(); ctx.arc(x, h - 10, sel ? 3.5 : 2.4, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  });
  const ph = (state.play.playing ? getPlayTime() : state.play.offset) / dur;
  if (ph > 0.0001 && ph <= 1) {
    const x = clamp(ph, 0, 1) * w;
    ctx.save(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, 3); ctx.lineTo(x, h - 3); ctx.stroke(); ctx.restore();
  }
}

/* ---------------- Playback ---------------- */
function ensurePlayCtx() {
  if (!state.play.ctx) state.play.ctx = new (window.AudioContext || window.webkitAudioContext)();
  return state.play.ctx;
}
function stopPlayback() {
  const p = state.play;
  if (p.src) { try { p.src.stop(); } catch (e) {} p.src = null; }
  p.timers.forEach(t => clearTimeout(t)); p.timers = [];
  if (p.raf) cancelAnimationFrame(p.raf); p.raf = 0;
  p.playing = false; p.offset = 0;
  const btn = $('#btnPlay'); if (btn) btn.classList.remove('active');
}
function getPlayTime() {
  const p = state.play;
  if (!p.ctx) return p.offset;
  return clamp((p.ctx.currentTime - p.startAt), 0, state.audio ? state.audio.duration : 0);
}
function togglePlay() {
  if (!state.audio) return;
  const p = state.play;
  if (p.playing) {
    p.offset = getPlayTime();
    if (p.src) { try { p.src.stop(); } catch (e) {} p.src = null; }
    p.playing = false; $('#btnPlay').classList.remove('active');
    if (p.raf) cancelAnimationFrame(p.raf); p.raf = 0;
    renderMainWave();
    return;
  }
  const ctx = ensurePlayCtx();
  if (ctx.state === 'suspended') ctx.resume();
  const buf = ctx.createBuffer(1, state.audio.samples.length, SR);
  buf.copyToChannel(state.audio.samples, 0);
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
  if (p.offset >= state.audio.duration - 0.02) p.offset = 0;
  src.start(0, p.offset);
  p.src = src; p.startAt = ctx.currentTime - p.offset; p.playing = true;
  $('#btnPlay').classList.add('active');
  src.onended = () => { if (p.src === src) { p.playing = false; p.src = null; p.offset = 0; $('#btnPlay').classList.remove('active'); renderMainWave(); } };
  const loop = () => {
    if (!p.playing) return;
    const t = getPlayTime();
    $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)}`;
    $('#seekBar').value = Math.round(t / state.audio.duration * 1000);
    renderMainWave();
    p.raf = requestAnimationFrame(loop);
  };
  p.raf = requestAnimationFrame(loop);
}
function playSlice(tSec, durSec = 0.16) {
  if (!state.audio) return;
  const ctx = ensurePlayCtx();
  if (ctx.state === 'suspended') ctx.resume();
  const a = Math.max(0, tSec - 0.012);
  const len = Math.min(Math.round(durSec * SR), state.audio.samples.length - Math.round(a * SR));
  if (len <= 0) return;
  const slice = state.audio.samples.slice(Math.round(a * SR), Math.round(a * SR) + len);
  const win = Math.min(Math.round(0.008 * SR), Math.floor(len / 4));
  for (let i = 0; i < win; i++) { slice[i] *= i / win; slice[len - 1 - i] *= i / win; }
  const buf = ctx.createBuffer(1, len, SR); buf.copyToChannel(slice, 0);
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination); src.start();
}

/* ---------------- Mic & live record ---------------- */
const mic = { stream: null, ctx: null, src: null, node: null, mute: null };
const rec = { active: false, chunks: [], total: 0, sr: 0, startWall: 0, keys: [], keyTimes: [], raf: 0 };
async function openMicStream() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('麦克风不可用');
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    video: false
  });
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!mic.ctx) mic.ctx = new AC();
  if (mic.ctx.state === 'suspended') await mic.ctx.resume();
  return { stream, ctx: mic.ctx, sr: mic.ctx.sampleRate };
}
function closeMicStream() {
  if (mic.node) { try { mic.node.disconnect(); } catch (e) {} mic.node = null; }
  if (mic.mute) { try { mic.mute.disconnect(); } catch (e) {} mic.mute = null; }
  if (mic.src) { try { mic.src.disconnect(); } catch (e) {} mic.src = null; }
  if (mic.stream) { mic.stream.getTracks().forEach(t => t.stop()); mic.stream = null; }
}
function startLiveRecord() {
  if (cal.active) { toast('校准中'); return; }
  if (rec.active) return;
  openMicStream().then(({ stream, ctx, sr }) => {
    mic.stream = stream; mic.ctx = ctx;
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(2048, 1, 1);
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(ctx.destination);
    mic.src = src; mic.node = node; mic.mute = mute;
    rec.active = true; rec.chunks = []; rec.total = 0; rec.sr = sr;
    rec.startWall = performance.now(); rec.keys = []; rec.keyTimes = [];
    node.onaudioprocess = e => {
      if (!rec.active) return;
      const inp = e.inputBuffer.getChannelData(0);
      rec.chunks.push(new Float32Array(inp)); rec.total += inp.length;
    };
    $('#btnRec').classList.add('active');
    $('#liveRefBox').hidden = false;
    const ta = $('#liveRefInput'); ta.value = '';
    setTimeout(() => ta.focus(), 80);
    const tick = () => {
      if (!rec.active) return;
      $('#recTimer').textContent = ((performance.now() - rec.startWall) / 1000).toFixed(1);
      rec.raf = requestAnimationFrame(tick);
    };
    rec.raf = requestAnimationFrame(tick);
  }).catch(err => toast(err.message || '麦克风不可用'));
}
function stopLiveRecord() {
  if (!rec.active) return;
  rec.active = false; cancelAnimationFrame(rec.raf);
  const sr = rec.sr; const total = rec.total;
  const all = new Float32Array(total);
  let off = 0; for (const c of rec.chunks) { all.set(c, off); off += c.length; }
  const captured = rec.keys.join('');
  const text = ($('#liveRefInput').value || '').trim();
  const timed = rec.keyTimes.map((t, i) => ({ key: rec.keys[i], t }));
  closeMicStream();
  $('#btnRec').classList.remove('active');
  $('#liveRefBox').hidden = true;
  if (all.length < 100) { toast('录音太短'); return; }
  state.ref.pinyin = captured || text.toLowerCase().replace(/[^a-z ]/g, '');
  state.ref.chinese = /[\u4e00-\u9fff]/.test(text) ? text : '';
  state.ref.timed = captured && timed.length ? timed : null;
  $('#refPinyin').value = state.ref.pinyin;
  $('#refChinese').value = state.ref.chinese;
  setAudio(all, sr, 'rec');
  if (state.profile) { runTranscribe(); if (state.ref.pinyin) runCompare(); }
  else runTranscribe();
}
function startLiveKeyCapture() {
  const ta = $('#liveRefInput');
  ta.addEventListener('keydown', e => {
    if (!rec.active) return;
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    let k = null;
    if (e.key === ' ') k = ' ';
    else if (/^[a-zA-Z]$/.test(e.key)) k = e.key.toLowerCase();
    if (k != null) { rec.keys.push(k); rec.keyTimes.push((performance.now() - rec.startWall) / 1000); }
  });
}

/* ---------------- Calibration ---------------- */
const cal = {
  active: false, order: KEYS.slice(), idx: 0, tapsPerKey: 3,
  gateOpen: false, waitingSwitch: false,
  clipChunks: [], clipSamples: 0,
  taps: [], lastTapT: -9, burst: null,
  noiseFloor: 0.008,
  captured: {}, sr: 0, switchTimer: null,
};
function setupEls() {
  return {
    key: $('#setupKey'), dots: $('#setupDots'), step: $('#setupStep'),
    bar: $('#setupBar'), meter: $('#setupMeter'), status: $('#setupStatus'),
    strip: $('#setupKeys'),
  };
}
function updateSetupUI() {
  const els = setupEls();
  const captured = state.profile ? state.profile.keys : {};
  const n = Object.keys(captured).filter(k => captured[k] && captured[k].length).length;
  els.step.textContent = `${n} / 27`;
  els.bar.style.width = (n / 27 * 100) + '%';
  renderKeyStrip();
}
function renderKeyStrip() {
  const strip = $('#setupKeys'); if (!strip) return;
  if (strip.children.length !== KEYS.length) {
    strip.innerHTML = KEYS.map(() => '<i></i>').join('');
  }
  const captured = state.profile ? state.profile.keys : {};
  const curK = cal.active ? cal.order[cal.idx] : null;
  KEYS.forEach((k, i) => {
    const el = strip.children[i];
    const done = !!(captured[k] && captured[k].length);
    el.className = done ? 'done' : (k === curK ? 'cur' : '');
  });
}
function setSetupStatus(t) { $('#setupStatus').textContent = t; }
function setSetupKey(k) { $('#setupKey').textContent = k == null ? '✓' : dispKey(k); }
function updateSetupDots(n) { $$('#setupDots i').forEach((d, i) => d.classList.toggle('on', i < n)); }
function restoreSetupIdle() {
  updateSetupUI();
  setSetupKey(null);
  setSetupKey('A');
  setSetupStatus(state.profile ? '点击麦克风继续校准' : '点击麦克风开始');
  updateSetupDots(0);
  $('#setupMeter').style.width = '0%';
}
async function startCalibration() {
  if (rec.active) { toast('请先停止录音'); return; }
  if (cal.active) return;
  try {
    const { stream, ctx, sr } = await openMicStream();
    cal.sr = sr; cal.captured = {};
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(2048, 1, 1);
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(ctx.destination);
    mic.stream = stream; mic.ctx = ctx; mic.src = src; mic.node = node; mic.mute = mute;
    cal.active = true; cal.noiseFloor = 0.008;
    cal.order = KEYS.slice();
    // jump to first key not yet in profile
    let first = 0;
    while (first < KEYS.length && state.profile && state.profile.keys[KEYS[first]] && state.profile.keys[KEYS[first]].length) first++;
    if (first >= KEYS.length) first = 0;
    cal.idx = first;
    $('#btnCalStart').classList.add('active');
    node.onaudioprocess = calOnAudio;
    setTimeout(() => beginCalKey(), 400);
  } catch (err) {
    setSetupStatus(err.message || '麦克风不可用');
  }
}
function beginCalKey() {
  if (!cal.active) return;
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  if (cal.idx >= cal.order.length) { finishCalibration(); return; }
  const k = cal.order[cal.idx];
  cal.gateOpen = false; cal.waitingSwitch = false;
  cal.clipChunks = []; cal.clipSamples = 0;
  cal.taps = []; cal.lastTapT = -9; cal.burst = null;
  updateSetupDots(0);
  setSetupKey(k);
  setSetupStatus(`按 ${dispKey(k)} 三下`);
  renderKeyStrip();
  setTimeout(() => { if (cal.active && cal.order[cal.idx] === k) cal.gateOpen = true; }, 180);
}
function calOnAudio(e) {
  const inp = e.inputBuffer.getChannelData(0);
  const sr = cal.sr;
  let sum = 0; for (let i = 0; i < inp.length; i++) sum += inp[i] * inp[i];
  const rms = Math.sqrt(sum / inp.length);
  $('#setupMeter').style.width = clamp(rms * 600, 0, 100).toFixed(1) + '%';
  if (rms < 0.02) cal.noiseFloor = cal.noiseFloor * 0.94 + rms * 0.06;
  if (!cal.gateOpen || cal.waitingSwitch) return;
  cal.clipChunks.push(new Float32Array(inp));
  cal.clipSamples += inp.length;
  const frameSize = Math.max(1, Math.round(sr * 0.004));
  const thr = Math.max(0.012, cal.noiseFloor * 3.6);
  for (let off = 0; off + frameSize <= inp.length; off += frameSize) {
    let s = 0; for (let j = 0; j < frameSize; j++) { const v = inp[off + j]; s += v * v; }
    const a = Math.sqrt(s / frameSize);
    const tAbs = (cal.clipSamples - inp.length + off + frameSize) / sr;
    if (!cal.burst) {
      if (a > thr) cal.burst = { start: tAbs, peak: a, peakT: tAbs, lastAbove: tAbs };
    } else {
      if (a > cal.burst.peak) { cal.burst.peak = a; cal.burst.peakT = tAbs; }
      if (a > thr * 0.45) cal.burst.lastAbove = tAbs;
      else if (tAbs - cal.burst.lastAbove >= 0.010) {
        const b = cal.burst; cal.burst = null;
        const dur = b.lastAbove - b.start;
        if (dur >= 0.0015 && dur <= 0.09 && b.peak >= thr && (tAbs - cal.lastTapT) > 0.095) {
          cal.lastTapT = tAbs;
          cal.taps.push(b.peakT);
          updateSetupDots(cal.taps.length);
          if (cal.taps.length >= cal.tapsPerKey) {
            cal.gateOpen = false; cal.waitingSwitch = true;
            cal.switchTimer = setTimeout(finishCalKey, 160);
            break;
          }
        }
      }
    }
  }
}
function finishCalKey() {
  if (!cal.active) return;
  const k = cal.order[cal.idx];
  const total = cal.clipSamples;
  if (!total) return;
  const all = new Float32Array(total);
  let off = 0; for (const c of cal.clipChunks) { all.set(c, off); off += c.length; }
  const s16 = resampleTo16k(all, cal.sr);
  const times = cal.taps.slice(0, cal.tapsPerKey);
  const tmpls = [];
  for (const t of times) {
    const tRel = Math.min(Math.max(t, 0), s16.length / SR - 0.035);
    tmpls.push(makeTemplate(s16, tRel));
  }
  cal.captured[k] = tmpls;
  const merged = {
    version: FEAT_VER,
    tapsPerKey: cal.tapsPerKey,
    created: new Date().toISOString(),
    keys: { ...(state.profile ? state.profile.keys : {}), [k]: tmpls },
  };
  setProfile(merged);
  // advance to next key without templates
  let next = cal.idx + 1;
  while (next < cal.order.length && cal.captured[cal.order[next]]) next++;
  if (next >= cal.order.length) {
    finishCalibration();
  } else {
    cal.idx = next;
    beginCalKey();
  }
}
function finishCalibration() {
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  cal.active = false;
  closeMicStream();
  $('#btnCalStart').classList.remove('active');
  updateSetupDots(0);
  const n = state.profile ? Object.keys(state.profile.keys).filter(k => state.profile.keys[k].length).length : 0;
  if (n > 0) {
    showMain();
    toast(`已校准 ${n} 键`);
  } else {
    setSetupStatus('先校准或载入示例');
  }
}
function skipCalKey() {
  if (!cal.active) return;
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  cal.gateOpen = false;
  let next = cal.idx + 1;
  while (next < cal.order.length && cal.captured[cal.order[next]]) next++;
  if (next >= cal.order.length) { finishCalibration(); return; }
  cal.idx = next; beginCalKey();
}
function redoCalKey() { if (cal.active) beginCalKey(); }
function stopCalibration() {
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  if (!cal.active) return;
  cal.active = false; closeMicStream();
  $('#btnCalStart').classList.remove('active');
  updateSetupDots(0);
}
function handleCalAudioFile(file) {
  const row = $('#calImportRow'); row.hidden = false;
  $('#calLabelsInput').value = '';
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const s16 = await decodeAudioDataTo16k(reader.result);
      cal.pendingImportSamples = s16;
      const res = detectOnsets(s16, { ...state.params, minDist: 60 });
      setSetupStatus(`检测到 ${res.times.length} 次，填 ${res.times.length} 个标签`);
    } catch (err) { setSetupStatus('解码失败'); }
  };
  reader.readAsArrayBuffer(file);
}
function runCalImport() {
  const samples = cal.pendingImportSamples;
  if (!samples) { toast('先选择音频'); return; }
  const raw = $('#calLabelsInput').value.trim();
  const labels = raw.replace(/\s+/g, '').split('').map(ch => ch === '_' ? ' ' : ch.toLowerCase());
  if (!labels.length) { toast('标签为空'); return; }
  const res = buildProfileFromLabeledAudio(samples, labels, 'import');
  if (!res.ok) { setSetupStatus(res.msg); return; }
  $('#calImportRow').hidden = true;
  showMain();
  toast(`已生成 ${Object.keys(res.profile.keys).length} 键`);
}

/* ---------------- Demo samples ---------------- */
function decodeDemoBase64(which) {
  const s = window.DEMO_SAMPLES && window.DEMO_SAMPLES[which];
  if (!s) return null;
  const { samples } = decodeBase64PCM16(s.b64, window.DEMO_SAMPLES.sr || 16000);
  return { samples, meta: s };
}
function loadDemoCalibration() {
  const d = decodeDemoBase64('cal');
  if (!d) return null;
  const res = buildProfileFromLabeledAudio(d.samples, d.meta.labels, 'sample');
  return res;
}
function loadDemoAudio(alsoCompare = true) {
  const d = decodeDemoBase64('test');
  if (!d) { toast('无示例'); return; }
  state.ref.pinyin = d.meta.pinyin || '';
  state.ref.chinese = d.meta.chinese || '';
  state.ref.timed = d.meta.times ? d.meta.times.map((t, i) => ({ key: d.meta.labels[i], t })) : null;
  $('#refPinyin').value = state.ref.pinyin;
  $('#refChinese').value = state.ref.chinese;
  setAudio(d.samples, 16000, 'sample');
  if (state.profile) {
    setMode('classify');
    runTranscribe();
    if (alsoCompare) runCompare();
  } else {
    setMode('cluster');
    runTranscribe();
  }
}
function sampleAll() {
  if (!state.profile) { const r = loadDemoCalibration(); if (!r || !r.ok) { toast('示例校准失败'); return; } }
  loadDemoAudio(true);
  toast('示例完成');
}
async function loadOriginalKeyboard() {
  const orig = window.DEMO_SAMPLES && window.DEMO_SAMPLES.original;
  if (!orig || !orig.mp3B64) { toast('缺少原声'); return; }
  try {
    const bin = atob(orig.mp3B64); const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const s16 = await decodeAudioDataTo16k(bytes.buffer);
    state.ref = { pinyin: '', chinese: '', timed: null };
    $('#refPinyin').value = ''; $('#refChinese').value = '';
    setAudio(s16, 16000, 'original');
    setMode('cluster');
    runTranscribe();
    toast('已载入原声');
  } catch (e) { toast('解码失败'); }
}

/* ---------------- Mode / views ---------------- */
function setMode(mode) {
  state.mode = mode;
  $('#btnModeClassify').classList.toggle('active', mode === 'classify');
  $('#btnModeCluster').classList.toggle('active', mode === 'cluster');
}
function showSetup(canReturn) {
  stopCalibration();
  $('#setup').hidden = false;
  $('#main').hidden = true;
  $('#setupExit').hidden = !canReturn;
  updateSetupUI();
  restoreSetupIdle();
}
function showMain() {
  $('#setup').hidden = true;
  $('#main').hidden = false;
  updateStats();
  renderMainWave();
  if (state.audio && state.events.length) runTranscribe();
}

/* ---------------- Evaluation ---------------- */
function normalizeLetters(s) { return (s || '').toLowerCase().replace(/[^a-z ]/g, ''); }
function levenshteinAlign(a, b) {
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = 0; i <= n; i++) dp[i][0] = i;
  for (let j = 0; j <= m; j++) dp[0][j] = j;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1);
    }
  }
  const ops = [];
  let i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
      ops.push({ type: a[i - 1] === b[j - 1] ? 'eq' : 'sub', ref: a[i - 1], pred: b[j - 1], ri: i - 1, pi: j - 1 });
      i--; j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ type: 'del', ref: a[i - 1], pred: null, ri: i - 1, pi: -1 });
      i--;
    } else {
      ops.push({ type: 'ins', ref: null, pred: b[j - 1], ri: -1, pi: j - 1 });
      j--;
    }
  }
  ops.reverse();
  return { ops, dist: dp[n][m] };
}
function levenshteinPlain(a, b) {
  const n = a.length, m = b.length;
  let prev = Array.from({ length: m + 1 }, (_, j) => j);
  for (let i = 1; i <= n; i++) {
    const cur = [i];
    for (let j = 1; j <= m; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[m];
}
function clearEvaluation() {
  ['mAcc', 'mPrec', 'mRec', 'mEdit', 'mCount', 'mCer'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = '—'; });
  $('#alignBox').innerHTML = '';
  $('#confusionBox').innerHTML = '';
  const c = $('#waveTimeline'); if (c) { const f = getDprCanvas(c); }
  state.lastCompare = null;
}
function runCompare() {
  state.ref.pinyin = $('#refPinyin').value;
  state.ref.chinese = $('#refChinese').value;
  let refPy = normalizeLetters(state.ref.pinyin);
  const refZh = state.ref.chinese.trim();
  if (!refPy && refZh) {
    refPy = chineseToPinyin(refZh);
    if (refPy) { $('#refPinyin').value = refPy; state.ref.pinyin = refPy; }
  }
  if (!refPy) { toast('填写参考'); return; }
  if (!state.transcripts && state.mode === 'classify') runTranscribe();
  const predRaw = currentLetterString();
  if (!predRaw) { toast('先生成转录'); return; }
  const pred = state.mode === 'cluster' ? predRaw.toLowerCase() : predRaw.replace(/[^a-z ?]/gi, '').toLowerCase();
  const align = levenshteinAlign(refPy, pred);
  const eq = align.ops.filter(o => o.type === 'eq').length;
  const sub = align.ops.filter(o => o.type === 'sub').length;
  const del = align.ops.filter(o => o.type === 'del').length;
  const ins = align.ops.filter(o => o.type === 'ins').length;
  const nRef = refPy.length, nPred = pred.length;
  const acc = (nRef || nPred) ? eq / Math.max(nRef, nPred) : 0;
  const prec = nPred ? eq / nPred : 0;
  const rec = nRef ? eq / nRef : 0;
  $('#mAcc').textContent = (acc * 100).toFixed(1) + '%';
  $('#mPrec').textContent = (prec * 100).toFixed(1) + '%';
  $('#mRec').textContent = (rec * 100).toFixed(1) + '%';
  $('#mEdit').textContent = String(align.dist);
  $('#mEdit').title = `替${sub} 漏${del} 多${ins}`;
  $('#mCount').textContent = `${nPred}/${nRef}`;
  let html = '';
  for (const op of align.ops) {
    if (op.type === 'eq') html += `<span class="al al-eq">${op.ref === ' ' ? '␣' : op.ref}</span>`;
    else if (op.type === 'sub') html += `<span class="al al-sub">${op.ref === ' ' ? '␣' : op.ref}→${op.pred === ' ' ? '␣' : op.pred}</span>`;
    else if (op.type === 'del') html += `<span class="al al-del">${op.ref === ' ' ? '␣' : op.ref}</span>`;
    else if (op.type === 'ins') html += `<span class="al al-ins">${op.pred === ' ' ? '␣' : op.pred}</span>`;
  }
  $('#alignBox').innerHTML = html || '<div class="empty">—</div>';
  const conf = new Map();
  align.ops.forEach(o => {
    if (o.type === 'sub') {
      const k = `${dispKey(o.ref)}→${dispKey(o.pred)}`;
      conf.set(k, (conf.get(k) || 0) + 1);
    }
  });
  const confBox = $('#confusionBox');
  if (!conf.size) confBox.innerHTML = '';
  else confBox.innerHTML = Array.from(conf.entries()).sort((a, b) => b[1] - a[1]).slice(0, 12)
    .map(([k, v]) => `<span class="conf-item">${k} ×${v}</span>`).join('');
  const decodedZh = ($('#outChinese').value || '').trim();
  if (refZh && decodedZh) {
    const d = levenshteinPlain(refZh, decodedZh);
    $('#mCer').textContent = (d / Math.max(refZh.length, decodedZh.length || 1) * 100).toFixed(1) + '%';
  } else $('#mCer').textContent = '—';
  state.lastCompare = { refPy, pred, align };
  renderTimeline(refPy, pred, align);
}
function renderTimeline(refPy, pred, align) {
  const canvas = $('#waveTimeline');
  const f = getDprCanvas(canvas);
  if (!f) return;
  const { ctx, w, h } = f;
  const ev = state.events;
  if (!ev.length) return;
  const tMax = state.audio ? state.audio.duration : ev[ev.length - 1].time + 0.5;
  const padL = 16, padR = 16, padT = 22, padB = 20;
  const X = t => padL + t / tMax * (w - padL - padR);
  const step = tMax > 30 ? 5 : (tMax > 10 ? 2 : (tMax > 4 ? 1 : 0.5));
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.07)'; ctx.fillStyle = 'var(--dim)'; ctx.fillStyle = '#6d8196'; ctx.font = '10px Consolas,monospace'; ctx.textAlign = 'center';
  for (let t = 0; t <= tMax + 0.001; t += step) {
    const x = X(t); ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillText(t.toFixed(step < 1 ? 1 : 0) + 's', x, h - 6);
  }
  ctx.restore();
  const laneRefY = padT + 18, lanePredY = h - padB - 24;
  ctx.save();
  ctx.strokeStyle = 'rgba(95,212,232,0.18)';
  ctx.beginPath(); ctx.moveTo(padL, laneRefY); ctx.lineTo(w - padR, laneRefY); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, lanePredY); ctx.lineTo(w - padR, lanePredY); ctx.stroke();
  ctx.restore();
  const predColors = new Array(pred.length).fill('#5fd4e8');
  if (state.mode === 'classify') {
    align.ops.forEach(o => { if (o.pi >= 0) predColors[o.pi] = o.type === 'eq' ? '#6fe0b0' : '#ff7f73'; });
  } else predColors.fill('#f3c77b');
  ev.forEach((e, i) => {
    if (i >= pred.length) return;
    const x = X(e.time); const col = predColors[i];
    ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, lanePredY - 7); ctx.lineTo(x, lanePredY + 7); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, lanePredY, 3, 0, Math.PI * 2); ctx.fill();
    if (ev.length <= 45) {
      ctx.font = '700 10px Consolas,monospace'; ctx.textAlign = 'center'; ctx.fillStyle = col;
      ctx.fillText(dispKey(pred[i]), x, lanePredY + 19);
    }
    ctx.restore();
  });
  const timed = state.ref.timed;
  if (timed && timed.length) {
    timed.forEach(u => {
      const k = u.key === '_' ? ' ' : u.key.toLowerCase();
      if (!/^[a-z ]$/.test(k)) return;
      const x = X(u.t);
      ctx.save(); ctx.strokeStyle = 'rgba(255,255,255,0.5)'; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, laneRefY - 8); ctx.lineTo(x, laneRefY + 8); ctx.stroke();
      ctx.setLineDash([]); ctx.fillStyle = '#cbd8e6'; ctx.font = '700 10px Consolas,monospace'; ctx.textAlign = 'center';
      ctx.fillText(dispKey(k), x, laneRefY - 12);
      ctx.restore();
    });
  } else if (refPy) {
    const arr = refPy.split('');
    ctx.save(); ctx.fillStyle = 'rgba(203,216,230,0.75)'; ctx.font = '700 10px Consolas,monospace'; ctx.textAlign = 'center';
    const span = w - padL - padR - 40;
    arr.forEach((ch, i) => ctx.fillText(dispKey(ch), padL + 20 + (arr.length > 1 ? i / (arr.length - 1) * span : 0), laneRefY - 12));
    ctx.restore();
  }
}

/* ---------------- File handlers ---------------- */
function handleAudioFile(file) {
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const s16 = await decodeAudioDataTo16k(reader.result);
      if (!s16.length) throw new Error('empty');
      state.ref = { pinyin: '', chinese: '', timed: null };
      $('#refPinyin').value = ''; $('#refChinese').value = '';
      setAudio(s16, 16000, file.name);
      if (state.profile) { setMode('classify'); runTranscribe(); }
      else { setMode('cluster'); runTranscribe(); }
      toast(`已载入 ${file.name} · ${state.events.length} 次`);
    } catch (err) { toast('解码失败'); }
  };
  reader.readAsArrayBuffer(file);
}
function exportProfile() {
  if (!state.profile) return;
  downloadBlob('keyscribe_profile.json', JSON.stringify(state.profile), 'application/json');
  toast('已导出');
}
function importProfileFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const p = JSON.parse(reader.result);
      if (!p.version || !p.keys) throw new Error('bad');
      setProfile(p);
      showMain();
      toast(`已导入 ${Object.keys(p.keys).length} 键`);
    } catch (err) { setSetupStatus('格式错误'); }
  };
  reader.readAsText(file);
}

/* ---------------- Bind ---------------- */
function bindUI() {
  // setup
  $('#setupExit').addEventListener('click', () => showMain());
  $('#btnCalStart').addEventListener('click', () => { if (cal.active) { stopCalibration(); finishCalibration(); } else startCalibration(); });
  $('#btnCalSkip').addEventListener('click', skipCalKey);
  $('#btnCalRedo').addEventListener('click', redoCalKey);
  $('#btnCalDone').addEventListener('click', finishCalibration);
  $('#btnCalSample').addEventListener('click', () => {
    const r = loadDemoCalibration();
    if (!r || !r.ok) { setSetupStatus('示例失败'); return; }
    showMain();
    loadDemoAudio(true);
    toast('示例完成');
  });
  $('#btnCalImportJson').addEventListener('click', () => $('#fileProfile').click());
  $('#fileProfile').addEventListener('change', e => { const f = e.target.files[0]; if (f) importProfileFile(f); e.target.value = ''; });
  $('#btnCalImportAudio').addEventListener('click', () => $('#fileCalAudio').click());
  $('#fileCalAudio').addEventListener('change', e => { const f = e.target.files[0]; if (f) handleCalAudioFile(f); e.target.value = ''; });
  $('#btnCalImportRun').addEventListener('click', runCalImport);

  // main toolbars
  $('#btnNavCal').addEventListener('click', () => showSetup(true));
  $('#btnNavHelp').addEventListener('click', () => { $('#helpModal').hidden = false; });
  $('#btnCloseHelp').addEventListener('click', () => { $('#helpModal').hidden = true; });
  $('#helpModal').addEventListener('click', e => { if (e.target.id === 'helpModal') $('#helpModal').hidden = true; });

  $('#btnRec').addEventListener('click', () => { if (rec.active) stopLiveRecord(); else startLiveRecord(); });
  $('#btnUpload').addEventListener('click', () => $('#fileAudio').click());
  $('#fileAudio').addEventListener('change', e => { const f = e.target.files[0]; if (f) handleAudioFile(f); e.target.value = ''; });
  $('#btnSample').addEventListener('click', sampleAll);
  $('#btnEmptySample').addEventListener('click', sampleAll);
  $('#btnOriginal').addEventListener('click', loadOriginalKeyboard);
  $('#btnPlay').addEventListener('click', togglePlay);
  $('#seekBar').addEventListener('input', e => {
    if (!state.audio) return;
    const t = (+e.target.value / 1000) * state.audio.duration;
    if (state.play.playing) {
      const p = state.play;
      if (p.src) { try { p.src.stop(); } catch (err) {} p.src = null; }
      p.playing = false; p.offset = t; p.raf && cancelAnimationFrame(p.raf);
      togglePlay();
    } else { state.play.offset = t; }
    $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)}`;
    renderMainWave();
  });

  // settings popover
  $('#btnSettings').addEventListener('click', e => { e.stopPropagation(); $('#settingsPop').hidden = !$('#settingsPop').hidden; });
  document.addEventListener('click', e => { if (!e.target.closest('.pop-wrap')) $('#settingsPop').hidden = true; });

  // sliders
  const bindSlider = (id, outId, fmt, onInput) => {
    const el = $(id), out = $(outId);
    el.addEventListener('input', () => { out.textContent = fmt(+el.value); onInput && onInput(+el.value); });
  };
  bindSlider('#sldSens', '#outSens', v => (v / 10).toFixed(1), v => { state.params.sens = v / 10; if (state.audio) runDetection(); });
  bindSlider('#sldDist', '#outDist', v => v + 'ms', v => { state.params.minDist = v; if (state.audio) runDetection(); });
  bindSlider('#sldProm', '#outProm', v => (v / 100).toFixed(2), v => { state.params.prom = v / 100; if (state.audio) runDetection(); });
  bindSlider('#sldThresh', '#outThresh', v => (v / 100).toFixed(2), () => { if (state.transcripts) { const th = parseFloat($('#sldThresh').value) / 100; state.transcripts.forEach(t => { t.pred = t.score >= th ? t.key : '?'; }); renderClassifyResult(th); } });
  bindSlider('#sldCluster', '#outCluster', v => (v / 100).toFixed(2), () => { if (state.mode === 'cluster' && state.events.length) runTranscribe(); });

  // mode
  $('#btnModeClassify').addEventListener('click', () => {
    if (!state.profile) { toast('先校准'); showSetup(true); return; }
    setMode('classify');
    if (state.audio && state.events.length) runTranscribe();
  });
  $('#btnModeCluster').addEventListener('click', () => {
    setMode('cluster');
    if (state.audio && state.events.length) runTranscribe();
  });

  // transcript buttons
  $('#btnTranscribe').addEventListener('click', runTranscribe);
  $('#btnCopyLetters').addEventListener('click', () => { const v = $('#outLetters').value; if (v) navigator.clipboard?.writeText(v).then(() => toast('已复制')); });
  $('#btnCopyZh').addEventListener('click', () => { const v = $('#outChinese').value; if (v) navigator.clipboard?.writeText(v).then(() => toast('已复制')); });
  $('#btnUseAsRef').addEventListener('click', () => {
    const v = $('#outLetters').value; if (!v) return;
    $('#refPinyin').value = v; state.ref.pinyin = v;
    if ($('#outChinese').value && !$('#refChinese').value) $('#refChinese').value = $('#outChinese').value;
    runCompare();
  });
  $('#btnDlJson').addEventListener('click', () => {
    const obj = {
      audio: state.audio ? { name: state.audio.name, duration: +state.audio.duration.toFixed(2) } : null,
      letters: $('#outLetters').value, chinese: $('#outChinese').value,
      events: state.events.map((ev, i) => {
        const t = state.transcripts ? state.transcripts[i] : null;
        return { i: i + 1, time: +ev.time.toFixed(4), pred: t ? (t.manual != null ? t.manual : t.pred) : (state.clusterInfo ? clusterLabel(state.clusterInfo.seq[i]) : '?'), conf: t ? +t.conf.toFixed(3) : null };
      }),
    };
    downloadBlob('keyscribe_result.json', JSON.stringify(obj, null, 2), 'application/json');
  });
  $('#btnDlTxt').addEventListener('click', () => {
    const txt = `${$('#outLetters').value}\n${$('#outChinese').value}\n`;
    downloadBlob('keyscribe_transcript.txt', txt, 'text/plain;charset=utf-8');
  });
  $('#outChinese').addEventListener('input', () => { if (state.ref.chinese) runCompare(); });

  // compare
  $('#btnCompare').addEventListener('click', runCompare);
  $('#refPinyin').addEventListener('input', () => { state.ref.pinyin = $('#refPinyin').value; });
  $('#refChinese').addEventListener('input', () => { state.ref.chinese = $('#refChinese').value; });

  // waveform interactions
  const wave = $('#waveMain');
  wave.addEventListener('click', e => {
    if (!state.audio) return;
    const rect = wave.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const ratio = clamp(x / rect.width, 0, 1);
    const t = ratio * state.audio.duration;
    let hit = -1, bestD = 12;
    state.events.forEach((ev, i) => {
      const ex = ev.time / state.audio.duration * rect.width;
      const d = Math.abs(ex - x);
      if (d < bestD) { bestD = d; hit = i; }
    });
    if (hit >= 0) {
      state.selectedEvent = hit;
      playSlice(state.events[hit].time, 0.18);
      renderMainWave();
      if (state.transcripts) {
        const tr = state.transcripts[hit];
        toast(`${(hit + 1)} · ${dispKey(tr.manual != null ? tr.manual : tr.pred)} · ${(tr.conf * 100).toFixed(0)}%`, 1400);
      }
    } else {
      state.selectedEvent = -1;
      state.play.offset = t;
      $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)}`;
      $('#seekBar').value = Math.round(ratio * 1000);
      renderMainWave();
    }
  });

  startLiveKeyCapture();
  let rt;
  window.addEventListener('resize', () => {
    clearTimeout(rt); rt = setTimeout(() => { renderMainWave(); if (state.lastCompare) renderTimeline(state.lastCompare.refPy, state.lastCompare.pred, state.lastCompare.align); }, 120);
  });
}

/* ---------------- Init ---------------- */
function init() {
  initPinyinDict();
  bindUI();
  renderKeyStrip();
  const saved = loadProfileFromStorage();
  if (saved) {
    state.profile = saved;
    state.profile.loo = computeLOO(saved);
    showMain();
  } else {
    showSetup(false);
  }
  clearEvaluation();
}
document.addEventListener('DOMContentLoaded', init);

})();
