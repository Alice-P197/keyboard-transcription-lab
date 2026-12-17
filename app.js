/* ==========================================================================
   听键成文 · KeyScribe — 键盘声转录实验室
   纯客户端：Web Audio / 麦克风采集 / RMS 包络起音检测 / 24带 Mel 声学指纹
   k-NN 模板分类 / 无监督聚类 / 全拼→中文 Viterbi 解码 / 真值对齐评测
   ========================================================================== */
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

/* ---------------- State ---------------- */
const state = {
  audio: null,          // {samples: Float32Array @16k, sr:16000, duration, name}
  env: null, hopSec: 0.002,
  events: [],           // {i, time, amp, vecs:[3][96]}
  params: { sens: 3.0, minDist: 45, prom: 0.35 },
  mode: 'classify',
  profile: null,        // {version, tapsPerKey, keys:{k:[{v:[3][...]}]}, created}
  clusterInfo: null,    // {clusters, seq}
  ref: { pinyin: '', chinese: '', timed: null },
  lastCompare: null,
  sampleTruth: null,    // {labels, times, pinyin, chinese}
  selectedEvent: -1,
  play: { ctx: null, src: null, startAt: 0, offset: 0, playing: false, raf: 0, timers: [] },
};

/* ---------------- Utilities ---------------- */
function toast(msg, ms = 2600) {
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
    // light anti-alias smoothing before decimation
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
function encodeWav16k(samples, sr = 16000) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const wr = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  wr(0, 'RIFF'); dv.setUint32(4, 36 + n * 2, true); wr(8, 'WAVE'); wr(12, 'fmt ');
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  wr(36, 'data'); dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) dv.setInt16(44 + i * 2, clamp(samples[i], -1, 1) * 32767, true);
  return buf;
}
async function decodeAudioDataTo16k(arrayBuffer) {
  const AC = window.AudioContext || window.webkitAudioContext;
  const ctx = new AC();
  let buf;
  try {
    buf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    try { await ctx.close(); } catch (e) {}
  }
  const ch0 = buf.getChannelData(0);
  let mono;
  if (buf.numberOfChannels > 1) {
    const ch1 = buf.getChannelData(1);
    mono = new Float32Array(ch0.length);
    for (let i = 0; i < ch0.length; i++) mono[i] = (ch0[i] + ch1[i]) * 0.5;
  } else mono = ch0;
  const s = resampleTo16k(mono, buf.sampleRate);
  return s;
}

/* ---------------- FFT & Mel feature ---------------- */
const NFFT = 256, NHOP = 16, NWIN = 64, NMELS = 24;
const hannWin = new Float64Array(NWIN);
for (let i = 0; i < NWIN; i++) hannWin[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (NWIN - 1));

// precompute FFT tables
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
// Mel filterbank (24 x 129) at 16k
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

// Compute one 96-dim normalized feature vector at time tSec (+ shiftMs)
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
  const nFrames = Math.floor((segLen - NWIN) / NHOP) + 1; // 28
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
  // envelope 24 bins, 1ms hop, 2ms window
  const env = new Float64Array(24);
  let envMax = 1e-9;
  for (let i = 0; i < 24; i++) {
    const s0 = i * 16; let acc = 0;
    for (let j = 0; j < 32; j++) { const v = seg[s0 + j] || 0; acc += v * v; }
    env[i] = Math.sqrt(acc / 32); if (env[i] > envMax) envMax = env[i];
  }
  // center each spectral component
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
function cosine(a, b) {
  let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; return d;
}

// Expose averages of mel for the last click (for feature canvas preview)
let lastFeatureMel = null;
function computeFeaturePreview(samples, tSec) {
  const v = computeFeatureVec(samples, tSec, 0);
  // raw mean vector ~ first 24 bands centered; show absolute-ish values
  const out = new Float32Array(24);
  for (let i = 0; i < 24; i++) out[i] = v[i];
  lastFeatureMel = out;
  return out;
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
  const { env, hop, hopSec } = computeEnvelope(samples);
  if (!env.length) return { env, hopSec, times: [], amps: [] };
  const floor = Math.max(1e-5, percentile(env, 20));
  const p95 = Math.max(floor, percentile(env, 95));
  const thr = Math.max(floor * (0.8 + 0.7 * params.sens), p95 * 0.09);
  const minFrames = Math.max(1, Math.round(params.minDist / (hopSec * 1000)));
  // local maxima above thr
  const cands = [];
  for (let i = 1; i < env.length - 1; i++) {
    if (env[i] >= thr && env[i] >= env[i - 1] && env[i] >= env[i + 1]) cands.push(i);
  }
  cands.sort((a, b) => env[b] - env[a]);
  const selected = [];
  const winFrames = Math.round(0.03 / hopSec); // 30ms valley window
  const ringFrames = Math.round(0.12 / hopSec);
  for (const i of cands) {
    if (selected.some(j => Math.abs(j - i) < minFrames)) continue;
    // same-burst ringing merge: if valley between peaks stays high, it's one click
    let sameBurst = false;
    for (const j of selected) {
      if (Math.abs(j - i) >= ringFrames) continue;
      const a = Math.min(j, i), b = Math.max(j, i);
      let valley = env[a];
      for (let k = a; k <= b; k++) if (env[k] < valley) valley = env[k];
      if (valley > 0.32 * Math.min(env[i], env[j])) { sameBurst = true; break; }
    }
    if (sameBurst) continue;
    // prominence relative to local valley
    let lo = env[i], hi = env[i];
    const a = Math.max(0, i - winFrames), b = Math.min(env.length - 1, i + winFrames);
    for (let k = a; k <= b; k++) { if (env[k] < lo) lo = env[k]; if (env[k] > hi) hi = env[k]; }
    const prom = env[i] - Math.max(lo, thr * 0.3);
    if (prom < thr * params.prom) continue;
    selected.push(i);
  }
  selected.sort((a, b) => a - b);
  const times = selected.map(i => i * hopSec);
  const amps = selected.map(i => env[i]);
  return { env, hopSec, times, amps };
}

/* ---------------- Audio set / analysis ---------------- */
function setAudio(samples, sr, name, keepRef = false) {
  stopPlayback();
  const s16 = resampleTo16k(samples, sr);
  state.audio = { samples: s16, sr: SR, duration: s16.length / SR, name: name || '音频' };
  state.events = [];
  state.clusterInfo = null;
  state.sampleTruth = null;
  state.selectedEvent = -1;
  if (!keepRef) { /* keep references unless caller resets */ }
  $('#audioMetaTag').textContent = `${state.audio.duration.toFixed(2)}s · 16 kHz`;
  $('#audioMetaTag').classList.add('on');
  $('#audioName').textContent = name || '';
  $('#audioPlayRow').hidden = false;
  $('#sampleTruth').hidden = true;
  runDetection();
  onAudioChanged();
}
function onAudioChanged() {
  stopPlayback();
  renderMainWave();
  renderResultEmpty();
  $('#btnTranscribe').disabled = !state.audio || !state.events.length;
  clearEvaluation();
}
function runDetection(keepTranscript = false) {
  if (!state.audio) { state.events = []; renderMainWave(); updateDetStats(); return; }
  const res = detectOnsets(state.audio.samples, state.params);
  state.env = res.env; state.hopSec = res.hopSec;
  state.events = res.times.map((t, i) => ({ i, time: t, amp: res.amps[i], vecs: null }));
  updateDetStats();
  updateBadge();
  renderMainWave();
  $('#btnTranscribe').disabled = !state.events.length;
  if (!keepTranscript) { state.clusterInfo = null; renderResultEmpty(); clearEvaluation(); }
  else { renderWavePlayState(); }
}
function updateDetStats() {
  const ev = state.events;
  $('#stCount').textContent = ev.length || '—';
  $('#stDur').textContent = state.audio ? state.audio.duration.toFixed(2) + 's' : '—';
  if (ev.length >= 2) {
    const ikis = [];
    for (let i = 1; i < ev.length; i++) ikis.push(ev[i].time - ev[i - 1].time);
    const mean = ikis.reduce((a, b) => a + b, 0) / ikis.length;
    const std = Math.sqrt(ikis.reduce((a, b) => a + (b - mean) * (b - mean), 0) / ikis.length);
    const maxSpeed = 1000 / Math.max(0.04, Math.min(...ikis));
    $('#stIKI').textContent = (mean * 1000).toFixed(0) + 'ms';
    $('#stSpeed').textContent = maxSpeed.toFixed(1) + '/s';
    $('#stStd').textContent = (std * 1000).toFixed(0) + 'ms';
  } else {
    $('#stIKI').textContent = '—'; $('#stSpeed').textContent = '—'; $('#stStd').textContent = '—';
  }
  $('#detTag').textContent = ev.length ? `检测到 ${ev.length} 次敲击` : (state.audio ? '未检测到敲击' : '等待音频');
}
function updateBadge() {
  $('#badgeEvents').textContent = `敲击 ${state.events.length || 0}`;
  const keysN = state.profile ? Object.keys(state.profile.keys).filter(k => state.profile.keys[k].length).length : 0;
  $('#badgeKeys').textContent = `校准 ${keysN}/27 键`;
  $('#badgeKeys').classList.toggle('on', keysN > 0);
}

/* ---------------- Templates & profiles ---------------- */
function makeTemplate(samples, tSec) {
  const vecs = computeEventVecs(samples, tSec);
  return { v: vecs.map(v => Array.from(v, x => Math.round(x * 10000) / 10000)) };
}
function computeLOO(profile) {
  const keys = Object.keys(profile.keys).filter(k => profile.keys[k].length);
  if (!keys.length) return null;
  let correct = 0, total = 0; const perKey = {};
  const all = [];
  keys.forEach(k => {
    perKey[k] = { c: 0, t: 0 };
    profile.keys[k].forEach((tpl, idx) => all.push({ k, idx, tpl }));
  });
  for (const item of all) {
    let bestK = '?', bestS = -1;
    for (const k of keys) {
      for (let j = 0; j < profile.keys[k].length; j++) {
        if (k === item.k && j === item.idx) continue;
        const tpl = profile.keys[k][j];
        let s = -1;
        for (const va of item.tpl.v) for (const vb of tpl.v) {
          // vectors are arrays; cosine ~ dot since normalized
          let d = 0; const A = va, B = vb;
          for (let z = 0; z < A.length; z++) d += A[z] * B[z];
          if (d > s) s = d;
        }
        if (s > bestS) { bestS = s; bestK = k; }
      }
    }
    total++; perKey[item.k].t++;
    if (bestK === item.k) { correct++; perKey[item.k].c++; }
  }
  return { acc: correct / total, correct, total, perKey };
}
function saveProfile() {
  if (!state.profile) { try { localStorage.removeItem(LS_PROFILE); } catch (e) {} return; }
  try {
    const copy = { ...state.profile, loo: state.profile.loo || null };
    localStorage.setItem(LS_PROFILE, JSON.stringify(copy));
  } catch (e) { console.warn('save profile failed', e); }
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
function setProfile(profile, sourceLabel) {
  state.profile = profile;
  if (profile) {
    profile.loo = computeLOO(profile);
    saveProfile();
  }
  updateModelUI(sourceLabel || '');
}
function updateModelUI(sourceLabel = '') {
  const p = state.profile;
  const keyNames = p ? Object.keys(p.keys).filter(k => p.keys[k].length) : [];
  const n = keyNames.length;
  const badge = $('#calBadge'); if (badge) badge.textContent = `${n} / 27`;
  $('#calLOO').textContent = (p && p.loo) ? `留一验证：${(p.loo.acc * 100).toFixed(1)}%（${p.loo.correct}/${p.loo.total}）` : '留一验证：—';
  if (p && n > 0) {
    $('#profileName').textContent = `${sourceLabel || '自定义校准配置'} · ${n} 个键 · 每键 ${Math.max(1, Math.round(Object.values(p.keys).reduce((a, b) => a + b.length, 0) / n))} 次模板`;
    $('#profileSub').textContent = `特征 v${p.version} · 96 维 · 3 时移 · 已保存在本机浏览器 localStorage`;
    $('#profileAcc').textContent = p.loo ? (p.loo.acc * 100).toFixed(1) + '%' : '—';
    $('#modelTag').textContent = `已校准 ${n} 键`;
    $('#modelTag').classList.add('on');
  } else {
    $('#profileName').textContent = '尚未加载校准配置';
    $('#profileSub').textContent = '前往下方「校准」区顺序按 27 个键（a–z + 空格），或载入内置样例校准';
    $('#profileAcc').textContent = '—';
    $('#modelTag').textContent = '未校准';
    $('#modelTag').classList.remove('on');
  }
  renderKeyGrid();
  updateBadge();
}
function buildProfileFromLabeledAudio(samples, labels, sourceLabel) {
  let res = null;
  for (const dist of [90, 80, 100, 60]) {
    const r = detectOnsets(samples, { ...state.params, minDist: dist, prom: 0.4 });
    if (r.times.length === labels.length) { res = r; break; }
    if (!res) res = r;
    if (dist === 60) res = r;
  }
  if (res.times.length !== labels.length) {
    return { ok: false, msg: `检测到 ${res.times.length} 次敲击，但标签有 ${labels.length} 个；请调整检测参数（建议最小间隔 55–70ms）后重试` };
  }
  const keys = {};
  const vecsAll = [];
  for (let i = 0; i < res.times.length; i++) {
    const lab = normLabel(labels[i]);
    if (!KEYS.includes(lab)) continue;
    if (!keys[lab]) keys[lab] = [];
    const tpl = makeTemplate(samples, res.times[i]);
    keys[lab].push(tpl);
    vecsAll.push({ lab, tpl });
  }
  const profile = {
    version: FEAT_VER, tapsPerKey: 0, created: new Date().toISOString(),
    keys, source: sourceLabel || 'audio-import',
  };
  const counts = Object.values(keys).map(a => a.length);
  profile.tapsPerKey = counts.length ? Math.round(counts.reduce((a, b) => a + b, 0) / counts.length) : 0;
  setProfile(profile, sourceLabel || '音频导入校准');
  // preview first template mel
  drawFeaturePreview(vecsAll.length ? vecsAll[0].tpl : null);
  return { ok: true, count: vecsAll.length, profile };
}

/* ---------------- Classification ---------------- */
function ensureEventVecs(ev) {
  if (ev.vecs) return ev.vecs;
  ev.vecs = computeEventVecs(state.audio.samples, ev.time);
  return ev.vecs;
}
function classifyEvents() {
  const p = state.profile;
  const keys = p ? Object.keys(p.keys).filter(k => p.keys[k].length) : [];
  if (!keys.length) return null;
  const logF = [];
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
    const conf = 1 / sum;
    results.push({ key: top.k, score: top.s, conf, margin: top.s - (scores[1] ? scores[1].s : 0), top3: scores.slice(0, 3), manual: null });
  }
  return results;
}
function runTranscribe() {
  if (!state.audio) { toast('请先录音、上传音频或载入样例'); return; }
  if (!state.events.length) { toast('未检测到敲击，请调高灵敏度或检查音频'); return; }
  if (state.mode === 'cluster') {
    state.clusterInfo = clusterEvents(parseFloat($('#sldCluster').value) / 100);
    state.transcripts = null;
    renderClusterResult();
    $('#resultTag').textContent = `聚类 ${state.clusterInfo.clusters.length} 类 · ${state.events.length} 敲击`;
    if (state.selectedEvent >= 0) drawFeaturePreview({ v: [Array.from(ensureEventVecs(state.events[state.selectedEvent])[1])] });
    return;
  }
  if (!state.profile) { toast('还没有校准配置：请先去「校准」或点「载入样例校准」'); return; }
  const res = classifyEvents();
  const thresh = parseFloat($('#sldThresh').value) / 100;
  state.transcripts = res.map(r => ({ ...r, pred: r.score >= thresh ? r.key : '?' }));
  renderClassifyResult(thresh);
  // feature preview for first event
  if (state.events.length) {
    const ev = state.events[0];
    drawFeaturePreview({ v: [Array.from(ensureEventVecs(ev)[1])] });
  }
}
function clusterEvents(threshold) {
  const clusters = []; // {sum: Float64Array(96), n, proto, events:[]}
  const seq = [];
  for (const ev of state.events) {
    const vecs = ensureEventVecs(ev);
    const v = vecs[1];
    let bestC = -1, bestS = -1;
    clusters.forEach((c, idx) => {
      let s = 0; for (let z = 0; z < 96; z++) s += c.proto[z] * v[z];
      if (s > bestS) { bestS = s; bestC = idx; }
    });
    let ci;
    if (bestS >= threshold) {
      ci = bestC; const c = clusters[ci]; c.events.push(ev); if (c.n < 50) { for (let z = 0; z < 96; z++) c.sum[z] += v[z]; c.n++; renormalizeProto(c); }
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

/* ---------------- Pinyin decode ---------------- */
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
  if (!n) return { text: '', tokens: [] };
  const LOGT = Math.log(pyTotal);
  const dp = new Float64Array(n + 1).fill(1e18);
  const back = new Array(n + 1).fill(null);
  dp[0] = 0;
  for (let i = 0; i < n; i++) {
    if (dp[i] >= 1e18) continue;
    let matched = false;
    for (const L of pyLens) {
      if (i + L > n) break;
      const sub = s.slice(i, i + L);
      const arr = pyMap.get(sub);
      if (!arr) continue;
      matched = true;
      const lim = Math.min(arr.length, 8);
      for (let j = 0; j < lim; j++) {
        const [w, f] = arr[j];
        const cost = dp[i] + (LOGT - Math.log(f));
        if (cost < dp[i + L]) { dp[i + L] = cost; back[i + L] = { prev: i, word: w, py: sub }; }
      }
    }
    // fallback for unknown letters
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
  return { text, tokens };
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
  $('#tokenWrap').innerHTML = '<div class="empty">还没有转录结果 — 载入样例或录音后点击「生成转录」</div>';
  $('#outLetters').value = '';
  $('#outChinese').value = '';
  $('#resultTag').textContent = '等待运行';
  state.transcripts = null;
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
    s += (p === '?' ? '?' : p);
  }
  return s;
}
function renderClassifyResult(thresh) {
  const wrap = $('#tokenWrap');
  const trs = state.transcripts;
  wrap.innerHTML = trs.map((t, i) => {
    const pred = t.manual != null ? t.manual : t.pred;
    const cls = t.manual != null ? 'manual' : (t.pred === '?' ? 'unk' : (t.conf < 0.6 ? 'low' : ''));
    const label = pred === ' ' ? '␣' : (pred === '?' ? '?' : pred.toUpperCase());
    const cand = pred === '?' ? '?' : pred;
    const opts = ['?', ...KEYS].map(k => {
      const sel = (k === cand) ? 'selected' : '';
      return `<option value="${k}" ${sel}>${k === ' ' ? '␣ (space)' : k.toUpperCase()}</option>`;
    }).join('');
    return `<div class="tok ${cls}" data-i="${i}" title="t=${t.time != null ? t.time.toFixed(3) : (state.events[i].time.toFixed(3))}s · sim=${t.score.toFixed(3)} · conf=${(t.conf * 100).toFixed(0)}% · top: ${t.top3.map(x => dispKey(x.k) + ':' + x.s.toFixed(2)).join(' ')}">
      <span>${label}</span><small>${(t.conf * 100).toFixed(0)}%</small>
      <select data-i="${i}">${opts}</select></div>`;
  }).join('');
  // bind selects
  $$('select', wrap).forEach(sel => {
    sel.addEventListener('click', e => e.stopPropagation());
    sel.addEventListener('change', e => {
      const i = +sel.dataset.i;
      const v = sel.value;
      const t = state.transcripts[i];
      const base = t.score >= thresh ? t.key : '?';
      t.manual = (v === base) ? null : v;
      refreshResultTexts();
    });
  });
  refreshResultTexts();
  $('#resultTag').textContent = `已分类 ${trs.length} 键 · 阈值 ${thresh.toFixed(2)}`;
}
function renderClusterResult() {
  const ci = state.clusterInfo;
  const wrap = $('#tokenWrap');
  wrap.innerHTML = ci.seq.map((c, i) => {
    const ev = state.events[i];
    return `<div class="tok cluster" data-i="${i}" title="聚类 ${clusterLabel(c)} · t=${ev.time.toFixed(3)}s · 相似度阈值 ${parseFloat($('#sldCluster').value) / 100}"><span>${clusterLabel(c)}</span><small>${ev.time.toFixed(2)}s</small></div>`;
  }).join('');
  $('#outLetters').value = currentLetterString();
  $('#outChinese').value = '';
}
function refreshResultTexts() {
  const letters = currentLetterString();
  $('#outLetters').value = letters;
  const clean = letters.replace(/[^a-z ]/gi, '').toLowerCase();
  $('#outChinese').value = clean ? decodePinyin(clean) : '';
  if (state.ref.pinyin) runCompare(false);
  updateBadge();
}

/* ---------------- Waveform rendering ---------------- */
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
  // grid
  ctx.save(); ctx.strokeStyle = 'rgba(115,216,232,0.07)'; ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) { const y = Math.round(h * i / 4) + 0.5; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  ctx.restore();
  if (!state.audio) {
    ctx.fillStyle = 'rgba(190,210,230,0.5)'; ctx.font = '700 15px "Microsoft YaHei UI",sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('还没有音频 — 点击上方「开始录音」「上传音频」或「合成样例」', w / 2, h / 2 - 4);
    return;
  }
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
  // selection segment shading
  const segs = [0, 3.0, 5.94, 7.44, 10.46, 14.25, 20.4, 23.23, 27.44];
  if (dur > 27 && Math.abs(dur - 28.51) < 1.2 && state.events.length > 150) {
    ctx.save();
    for (let i = 0; i < 8; i++) {
      const x0 = segs[i] / dur * w, x1 = segs[i + 1] / dur * w;
      ctx.fillStyle = i % 2 ? 'rgba(115,216,232,0.03)' : 'rgba(115,216,232,0.06)';
      ctx.fillRect(x0, 8, x1 - x0, h - 16);
    }
    ctx.restore();
  }
  // waveform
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
  // baseline
  ctx.save(); ctx.strokeStyle = 'rgba(115,216,232,0.25)'; ctx.beginPath(); ctx.moveTo(0, mid + 0.5); ctx.lineTo(w, mid + 0.5); ctx.stroke(); ctx.restore();

  // onset markers
  const ev = state.events;
  const dense = ev.length > 90;
  ev.forEach((e, idx) => {
    const x = e.time / dur * w;
    const sel = idx === state.selectedEvent;
    ctx.save();
    ctx.strokeStyle = sel ? 'rgba(121,225,240,0.9)' : 'rgba(255,208,138,0.32)';
    ctx.lineWidth = sel ? 1.6 : 1;
    if (!dense || sel) { ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, h - 8); ctx.stroke(); }
    ctx.fillStyle = sel ? '#79e1f0' : '#ffd08a';
    ctx.shadowColor = sel ? '#79e1f0' : '#ffd08a'; ctx.shadowBlur = sel ? 10 : 4;
    const dotY = h - 12;
    ctx.beginPath(); ctx.arc(x, dotY, sel ? 4 : 2.8, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    if (!dense && ev.length <= 90) {
      ctx.fillStyle = 'rgba(255,208,138,0.85)'; ctx.font = '700 10px Consolas,monospace'; ctx.textAlign = 'center';
      ctx.fillText(String(idx + 1), x, dotY - 8);
    }
    ctx.restore();
  });
  // playhead
  const ph = (state.play.playing ? getPlayTime() : state.play.offset) / dur;
  if (ph > 0.0001 && ph <= 1) {
    const x = clamp(ph, 0, 1) * w;
    ctx.save(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.3; ctx.shadowColor = '#79e1f0'; ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 4); ctx.stroke(); ctx.restore();
  }
}
function renderWavePlayState() { renderMainWave(); }

/* ---------------- Feature preview canvas ---------------- */
function drawFeaturePreview(tpl) {
  const canvas = $('#calFeatureCanvas');
  if (!canvas) return;
  canvas.hidden = false;
  const f = getDprCanvas(canvas);
  if (!f) return;
  const { ctx, w, h } = f;
  const vec = tpl && tpl.v ? tpl.v[1] : null;
  ctx.fillStyle = 'rgba(180,205,225,0.6)'; ctx.font = '600 11px "Microsoft YaHei UI",sans-serif';
  ctx.fillText('声学指纹预览（中心化 24 带 Mel 均值 + 包络）', 10, 16);
  if (!vec) return;
  const n = 24; const vals = new Float32Array(n);
  let maxAbs = 1e-6;
  for (let i = 0; i < n; i++) { vals[i] = vec[i]; maxAbs = Math.max(maxAbs, Math.abs(vals[i])); }
  const x0 = 14, y0 = 26, bw = (w - 28) / n, bh = h - 38, mid = y0 + bh / 2;
  for (let i = 0; i < n; i++) {
    const v = vals[i] / maxAbs;
    const bh2 = Math.max(1, Math.abs(v) * bh * 0.5);
    ctx.fillStyle = v >= 0 ? 'rgba(121,225,240,0.8)' : 'rgba(255,127,115,0.75)';
    ctx.fillRect(x0 + i * bw + 2, v >= 0 ? mid - bh2 : mid, bw - 4, bh2);
  }
  ctx.strokeStyle = 'rgba(255,255,255,0.15)'; ctx.beginPath(); ctx.moveTo(x0, mid); ctx.lineTo(w - 14, mid); ctx.stroke();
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
  const btn = $('#btnPlay'); if (btn) btn.textContent = '▶';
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
    p.playing = false; $('#btnPlay').textContent = '▶';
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
  $('#btnPlay').textContent = '❚❚';
  src.onended = () => { if (p.src === src) { p.playing = false; p.src = null; p.offset = 0; $('#btnPlay').textContent = '▶'; renderMainWave(); } };
  const loop = () => {
    if (!p.playing) return;
    const t = getPlayTime();
    $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)} s`;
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

/* ---------------- Live reference capture & Mic ---------------- */
const mic = { stream: null, ctx: null, src: null, node: null };
const rec = { active: false, chunks: [], total: 0, sr: 0, startWall: 0, keys: [], keyTimes: [], liveRef: '', raf: 0 };
async function openMicStream() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('当前浏览器不支持麦克风录音（或页面不是安全上下文）；请改用上传音频或样例');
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
  if (mic.src) { try { mic.src.disconnect(); } catch (e) {} mic.src = null; }
  if (mic.stream) { mic.stream.getTracks().forEach(t => t.stop()); mic.stream = null; }
}
function startLiveRecord() {
  if (cal.active) { toast('正在校准中，请先结束校准'); return; }
  if (rec.active) return;
  openMicStream().then(({ stream, ctx, sr }) => {
    mic.stream = stream; mic.ctx = ctx;
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(2048, 1, 1);
    mic.src = src; mic.node = node;
    rec.active = true; rec.chunks = []; rec.total = 0; rec.sr = sr;
    rec.startWall = performance.now(); rec.keys = []; rec.keyTimes = []; rec.liveRef = '';
    node.onaudioprocess = e => {
      if (!rec.active) return;
      const inp = e.inputBuffer.getChannelData(0);
      rec.chunks.push(new Float32Array(inp)); rec.total += inp.length;
    };
    src.connect(node);
    const mute = ctx.createGain(); mute.gain.value = 0; node.connect(mute); mute.connect(ctx.destination);
    mic.mute = mute;
    $('#btnRecord').classList.add('recording');
    $('#btnRecord').innerHTML = '<i></i> 停止录音';
    $('#liveRefBox').hidden = false;
    $('#liveKeyCapture').textContent = '—';
    const ta = $('#liveRefInput'); ta.value = '';
    setTimeout(() => ta.focus(), 100);
    const tick = () => {
      if (!rec.active) return;
      $('#recTimer').textContent = ((performance.now() - rec.startWall) / 1000).toFixed(1);
      rec.raf = requestAnimationFrame(tick);
    };
    rec.raf = requestAnimationFrame(tick);
    toast('正在录音：请在参考输入框里真实打字（英文字母/空格最佳）', 3200);
  }).catch(err => { toast(err.message || '麦克风启动失败'); });
}
function stopLiveRecord() {
  if (!rec.active) return;
  rec.active = false;
  cancelAnimationFrame(rec.raf);
  const sr = rec.sr; const total = rec.total;
  const all = new Float32Array(total);
  let off = 0; for (const c of rec.chunks) { all.set(c, off); off += c.length; }
  const refPinyinCaptured = rec.keys.join('');
  const refText = $('#liveRefInput').value || '';
  const timed = rec.keyTimes.map((t, i) => ({ key: rec.keys[i], t }));
  closeMicStream();
  $('#btnRecord').classList.remove('recording');
  $('#btnRecord').innerHTML = '<i></i> 开始录音';
  $('#liveRefBox').hidden = true;
  if (all.length < 100) { toast('录音太短，已忽略'); return; }
  // save reference
  let refPy = refPinyinCaptured;
  if (!refPy && refText) {
    // try derive from captured Chinese or letters
    refPy = chineseToPinyin(refText) || refText.toLowerCase().replace(/[^a-z ]/g, '');
  }
  state.ref.pinyin = refPy.trim();
  state.ref.chinese = refText.trim();
  state.ref.timed = (refPinyinCaptured && timed.length && refPinyinCaptured.trim() === state.ref.pinyin) ? timed : null;
  if (refPinyinCaptured && timed.length) state.ref.timed = timed;
  $('#refPinyin').value = state.ref.pinyin;
  $('#refChinese').value = state.ref.chinese;
  $('#refSourceHint').textContent = refPinyinCaptured
    ? `已从实时录音捕获 ${timed.length} 次真实按键作为参考真值 · 文本：「${refText.slice(0, 40)}」`
    : '实时录音未捕获到英文按键（可能用了输入法）；已尝试由参考文本推导拼音，您也可以手动修改参考。';
  setAudio(all, sr, `麦克风录音 (${(total / sr).toFixed(2)}s)`);
  runAfterAudioLoaded();
}
function startLiveKeyCapture() {
  const ta = $('#liveRefInput');
  ta.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    let k = null;
    if (e.key === ' ') k = ' ';
    else if (/^[a-zA-Z]$/.test(e.key)) k = e.key.toLowerCase();
    if (k == null) return;
    if (sim.active) {
      sim.keys.push(k); sim.keyTimes.push((performance.now() - sim.startWall) / 1000);
      $('#liveKeyCapture').textContent = sim.keys.join('').replace(/ /g, '␣');
    } else if (rec.active) {
      rec.keys.push(k); rec.keyTimes.push((performance.now() - rec.startWall) / 1000);
      $('#liveKeyCapture').textContent = rec.keys.join('').replace(/ /g, '␣');
    }
  });
}

/* ---------------- Simulated recording (no mic fallback) ---------------- */
const sim = { active: false, keys: [], keyTimes: [], startWall: 0, raf: 0 };
function synthClickJS(rng, kp, amp, dur = 0.07) {
  const n = Math.round(dur * SR);
  const out = new Float32Array(n);
  const jitter = (s) => (rng() * 2 - 1) * s;
  const modeList = kp.map(m => Array.isArray(m) ? m : [m.f, m.a, m.tau]);
  // draw per-mode random parameters ONCE (frequency, amplitude, decay, phase)
  const modes = modeList.map(([f, a, tau]) => ({
    f: f * (1 + jitter(0.012)),
    a: a * (1 + jitter(0.10)),
    tau: tau * (1 + jitter(0.08)),
    ph: rng() * Math.PI * 2,
  }));
  for (let i = 0; i < n; i++) {
    const t = i / SR; let v = 0;
    for (const m of modes) v += m.a * Math.exp(-t / m.tau) * Math.sin(2 * Math.PI * m.f * t + m.ph);
    out[i] = v;
  }
  // click transient noise
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const nz = (rng() * 2 - 1) * 0.32 * Math.exp(-t / 0.0022);
    const d = nz - prev; prev = nz;
    out[i] += d;
  }
  // normalize then scale
  let mx = 1e-9; for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(out[i]));
  const g = (amp * (0.84 + rng() * 0.16)) / mx;
  for (let i = 0; i < n; i++) out[i] *= g;
  return out;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function startSimRec() {
  if (rec.active) { toast('请先停止麦克风录音'); return; }
  if (sim.active) return;
  const kp = window.DEMO_SAMPLES && window.DEMO_SAMPLES.keyParams;
  if (!kp) { toast('缺少内置模拟键盘参数'); return; }
  sim.active = true; sim.keys = []; sim.keyTimes = []; sim.startWall = performance.now();
  $('#btnGenSim').classList.add('recording');
  $('#btnGenSim').innerHTML = '<i></i> 停止模拟录制';
  $('#liveRefBox').hidden = false;
  $('#liveKeyCapture').textContent = '—';
  const ta = $('#liveRefInput'); ta.value = ''; ta.placeholder = '在这里真实打字（英文字母/空格），系统会按你的按键与节奏现场合成敲击声并自动对比';
  setTimeout(() => ta.focus(), 100);
  $('#recTimer').textContent = '0.0';
  const tick = () => { if (!sim.active) return; $('#recTimer').textContent = ((performance.now() - sim.startWall) / 1000).toFixed(1); sim.raf = requestAnimationFrame(tick); };
  sim.raf = requestAnimationFrame(tick);
  toast('模拟录制中：请在参考框里用英文输入法打字，停止后自动合成敲击声并跑完整流程', 4000);
}
function stopSimRec() {
  if (!sim.active) return;
  sim.active = false; cancelAnimationFrame(sim.raf);
  $('#btnGenSim').classList.remove('recording');
  $('#btnGenSim').innerHTML = '⚡ 模拟录制（无麦备用）';
  $('#liveRefBox').hidden = true;
  const ta = $('#liveRefInput');
  const text = ta.value || '';
  const keys = sim.keys.slice(), times = sim.keyTimes.slice();
  if (!keys.length) { toast('没有捕获到字母按键（请用英文输入法重试）'); return; }
  const kp = window.DEMO_SAMPLES.keyParams;
  const rng = mulberry32(20261217 + keys.length * 131);
  const lead = 0.25;
  const dur = times[times.length - 1] + 0.55;
  const nTotal = Math.round((lead + dur + 0.25) * SR);
  const y = new Float32Array(nTotal);
  for (let i = 0; i < nTotal; i++) y[i] = (rng() * 2 - 1) * 0.0045;
  const timed = [];
  keys.forEach((k, i) => {
    const modes = kp[k] || kp['a'];
    const c = synthClickJS(rng, modes, 0.62 + rng() * 0.38);
    const t0 = lead + times[i] + 0.05;
    const i0 = Math.round(t0 * SR);
    for (let j = 0; j < c.length && i0 + j < y.length; j++) y[i0 + j] += c[j];
    timed.push({ key: k, t: t0 });
  });
  state.ref.pinyin = keys.join('');
  state.ref.chinese = text.trim();
  state.ref.timed = timed;
  $('#refPinyin').value = state.ref.pinyin;
  $('#refChinese').value = state.ref.chinese;
  $('#refSourceHint').textContent = `已模拟录制 ${keys.length} 次按键（真实节奏 ${dur.toFixed(2)}s）并合成敲击声，参考文本：「${text.slice(0, 40)}」`;
  state.sampleTruth = null; $('#sampleTruth').hidden = true;
  setAudio(y, SR, `模拟键盘录音 (${keys.length} 键 · ${dur.toFixed(2)}s)`);
  setMode(state.profile ? 'classify' : 'cluster');
  runAfterAudioLoaded();
  if (state.profile) { runTranscribe(); runCompare(true); }
}

/* ---------------- Calibration live controller ---------------- */
const cal = {
  active: false, order: KEYS.slice(), idx: 0, tapsPerKey: 3,
  gateOpen: false, waitingSwitch: false,
  clipChunks: [], clipSamples: 0, clipSamplesTotal: 0,
  taps: [], lastTapT: -9, burst: null,
  noiseFloor: 0.008, floorSamples: 0,
  captured: {}, node: null, src: null, mute: null, sr: 0, stream: null,
  switchTimer: null,
};
function calPromptKey() {
  const k = cal.order[cal.idx];
  return k == null ? null : k;
}
function renderKeyGrid() {
  const grid = $('#keyGrid');
  if (!grid) return;
  const captured = state.profile ? state.profile.keys : (cal.active ? cal.captured : {});
  grid.innerHTML = KEYS.map(k => {
    const n = captured && captured[k] ? captured[k].length : 0;
    const cur = cal.active && cal.order[cal.idx] === k;
    const cls = n ? 'done' : (cur ? 'current' : '');
    return `<div class="keycell ${cls}" data-k="${k === ' ' ? ' ' : k}">${dispKey(k)}<small>${n ? n + '次' : '待录'}</small></div>`;
  }).join('');
  $$('.keycell', grid).forEach(cell => {
    cell.addEventListener('click', () => {
      const k = cell.dataset.k;
      if (!cal.active) { toast('点击「开始校准」后可直接跳转到任意键'); return; }
      const i = cal.order.indexOf(k);
      if (i >= 0) { cal.idx = i; beginCalKey(); }
    });
  });
}
function setCalPrompt(label, big, sub) {
  $('#calPromptLabel').textContent = label;
  $('#calBigKey').textContent = big;
  $('#calPromptSub').textContent = sub;
}
function updateCalDots(n) {
  $$('#calDots i').forEach((d, i) => d.classList.toggle('on', i < n));
}
async function startCalibration() {
  if (rec.active) { toast('请先停止工作台录音'); return; }
  if (cal.active) return;
  try {
    const { stream, ctx, sr } = await openMicStream();
    cal.stream = stream; cal.sr = sr;
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(2048, 1, 1);
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(ctx.destination);
    cal.src = src; cal.node = node; cal.mute = mute;
    cal.active = true; cal.captured = {}; cal.noiseFloor = 0.008; cal.floorSamples = 0;
    cal.order = KEYS.slice();
    // start from first missing key if profile partially loaded? Start fresh full calibration; user can stop/save any time.
    cal.idx = 0;
    $('#btnCalStart').textContent = '● 校准中…';
    $('#btnCalStart').disabled = true;
    node.onaudioprocess = calOnAudio;
    cal.waitStartup(0.6).then(() => beginCalKey());
  } catch (err) {
    toast(err.message || '麦克风启动失败');
    setCalPrompt('麦克风不可用', '—', '请允许麦克风权限，或使用「从音频文件导入校准 / 载入样例校准」。');
  }
}
cal.waitStartup = function (sec) {
  return new Promise(resolve => {
    const start = performance.now();
    const check = () => {
      if (performance.now() - start >= sec * 1000) { resolve(); return; }
      setTimeout(check, 50);
    };
    check();
  });
};
function beginCalKey() {
  if (!cal.active) return;
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  // find next key index (within order) that is not skipped? We'll go sequentially; if user manually jumps, that's idx.
  if (cal.idx >= cal.order.length) { finishCalibration(); return; }
  const k = cal.order[cal.idx];
  cal.gateOpen = false; cal.waitingSwitch = false;
  cal.clipChunks = []; cal.clipSamples = 0; cal.clipSamplesTotal = 0;
  cal.taps = []; cal.lastTapT = -9; cal.burst = null;
  updateCalDots(0);
  setCalPrompt(`正在校准第 ${cal.idx + 1} / ${cal.order.length} 个键`, k === ' ' ? '␣' : k.toUpperCase(),
    `请连续按 ${k === ' ' ? '空格键' : k.toUpperCase() + ' 键'} ${cal.tapsPerKey} 下，间隔约 0.3 秒；录满后自动进入下一个键。`);
  $('#calTapInfo').textContent = `请敲击 ${dispKey(k)} — 0 / ${cal.tapsPerKey}`;
  renderKeyGrid();
  setTimeout(() => { if (cal.active && cal.order[cal.idx] === k) { cal.gateOpen = true; } }, 180);
}
function calOnAudio(e) {
  const inp = e.inputBuffer.getChannelData(0);
  const sr = cal.sr;
  // global RMS for level meter
  let sum = 0; for (let i = 0; i < inp.length; i++) sum += inp[i] * inp[i];
  const rms = Math.sqrt(sum / inp.length);
  const pct = clamp(rms * 600, 0, 100);
  $('#calMeterBar').style.width = pct.toFixed(1) + '%';
  // noise floor track
  if (rms < 0.02) { cal.noiseFloor = cal.noiseFloor * 0.94 + rms * 0.06; cal.floorSamples += inp.length; }
  if (!cal.gateOpen || cal.waitingSwitch) return;
  // append clip
  cal.clipChunks.push(new Float32Array(inp));
  cal.clipSamples += inp.length; cal.clipSamplesTotal += inp.length;
  // burst detection per ~4ms frame
  const frameSize = Math.max(1, Math.round(sr * 0.004));
  const thr = Math.max(0.012, cal.noiseFloor * 3.6);
  for (let off = 0; off + frameSize <= inp.length; off += frameSize) {
    let s = 0; for (let j = 0; j < frameSize; j++) { const v = inp[off + j]; s += v * v; }
    const a = Math.sqrt(s / frameSize);
    const tAbs = (cal.clipSamples - inp.length + off + frameSize) / sr; // time relative to clip start
    if (!cal.burst) {
      if (a > thr) { cal.burst = { start: tAbs, peak: a, peakT: tAbs, lastAbove: tAbs }; }
    } else {
      if (a > cal.burst.peak) { cal.burst.peak = a; cal.burst.peakT = tAbs; }
      if (a > thr * 0.45) cal.burst.lastAbove = tAbs;
      else {
        const dur = cal.burst.lastAbove - cal.burst.start;
        // only close burst if quiet for >= 10ms
        if (tAbs - cal.burst.lastAbove >= 0.010) {
          const b = cal.burst; cal.burst = null;
          if (dur >= 0.0015 && dur <= 0.09 && b.peak >= thr && (tAbs - cal.lastTapT) > 0.095) {
            cal.lastTapT = tAbs;
            cal.taps.push(b.peakT);
            updateCalDots(cal.taps.length);
            const k = cal.order[cal.idx];
            $('#calTapInfo').textContent = `已捕获 ${cal.taps.length} / ${cal.tapsPerKey} 次（${dispKey(k)}）`;
            if (cal.taps.length >= cal.tapsPerKey) {
              cal.gateOpen = false; cal.waitingSwitch = true;
              cal.switchTimer = setTimeout(finishCalKey, 180);
              break;
            }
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
  // use captured tap times relative to clip start (seconds)
  const times = cal.taps.slice(0, cal.tapsPerKey);
  const tmpls = [];
  for (const t of times) {
    const tRel = Math.min(Math.max(t, 0), s16.length / SR - 0.035);
    tmpls.push(makeTemplate(s16, tRel));
  }
  cal.captured[k] = tmpls;
  // update current profile incrementally
  const merged = { ...(state.profile ? { ...state.profile, keys: { ...state.profile.keys } } : { version: FEAT_VER, keys: {}, tapsPerKey: cal.tapsPerKey, created: new Date().toISOString() }), version: FEAT_VER };
  merged.keys = { ...merged.keys, [k]: tmpls };
  merged.tapsPerKey = cal.tapsPerKey;
  setProfile(merged, '麦克风实时校准');
  $('#calTapInfo').textContent = `${dispKey(k)} 已录入 ${tmpls.length} 次 ✓`;
  $('#calChevron')?.remove?.();
  // advance to next uncaptured key
  let next = cal.idx + 1;
  while (next < cal.order.length && cal.captured[cal.order[next]]) next++;
  if (next >= cal.order.length) {
    finishCalibration();
  } else {
    cal.idx = next;
    updateCalDots(0);
    setCalPrompt(`正在校准第 ${cal.idx + 1} / ${cal.order.length} 个键`, dispKey(cal.order[cal.idx]), '准备中…');
    cal.switchTimer = setTimeout(beginCalKey, 420);
  }
}
function finishCalibration() {
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  const wasActive = cal.active;
  cal.active = false;
  closeMicStream();
  cal.captured = {};
  $('#btnCalStart').disabled = false;
  $('#btnCalStart').textContent = '🎙 开始校准';
  updateCalDots(0);
  setCalPrompt('校准完成 / 已保存', '✓', '可回到工作台运行「生成转录」。如需重新校准某个键，点击左侧键格或再次开始校准。');
  $('#calTapInfo').textContent = '校准已保存到浏览器本地';
  renderKeyGrid();
  if (wasActive) toast('校准已保存');
}
function skipCalKey() {
  if (!cal.active) return;
  if (cal.switchTimer) { clearTimeout(cal.switchTimer); cal.switchTimer = null; }
  cal.gateOpen = false;
  let next = cal.idx + 1;
  while (next < cal.order.length && cal.captured[cal.order[next]]) next++;
  if (next >= cal.order.length) { finishCalibration(); return; }
  cal.idx = next;
  beginCalKey();
}
function redoCalKey() {
  if (!cal.active) {
    // if not active, just let user start calibration; or remove current captured key?
    toast('请先点击「开始校准」');
    return;
  }
  beginCalKey();
}

/* ---------------- Import calibration ---------------- */
function handleCalAudioFile(file) {
  const row = $('#calImportRow');
  row.hidden = false;
  $('#calLabelsInput').value = '';
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const s16 = await decodeAudioDataTo16k(reader.result);
      cal.pendingImportSamples = s16;
      const res = detectOnsets(s16, { ...state.params, minDist: 60 });
      $('#calLabelsInput').placeholder = `该音频检测到 ${res.times.length} 次敲击 — 请填入 ${res.times.length} 个标签（a-z，_ 表示空格）`;
      toast(`已解码 ${s16.length / SR}s，检测到 ${res.times.length} 次敲击，请填写对应标签`, 3800);
    } catch (err) {
      toast('音频解码失败：' + (err.message || err));
    }
  };
  reader.readAsArrayBuffer(file);
}
function runCalImport() {
  const samples = cal.pendingImportSamples;
  if (!samples) { toast('请先选择校准音频文件'); return; }
  const raw = $('#calLabelsInput').value.trim();
  // strip spaces, map _ to space
  const labels = raw.replace(/\s+/g, '').split('').map(ch => ch === '_' ? ' ' : ch.toLowerCase());
  if (!labels.length) { toast('请填写标签序列'); return; }
  const res = buildProfileFromLabeledAudio(samples, labels, '音频文件导入校准');
  if (!res.ok) { toast(res.msg, 4500); return; }
  toast(`校准完成：${res.count} 个点击模板，${Object.keys(res.profile.keys).length} 个键`);
  renderKeyGrid();
}

/* ---------------- Demo samples ---------------- */
function labelsToDisplay(labels) {
  return labels.map(k => (k === ' ' ? '␣' : k)).join('');
}
function decodeDemoBase64(which) {
  const s = window.DEMO_SAMPLES && window.DEMO_SAMPLES[which];
  if (!s) return null;
  const { samples } = decodeBase64PCM16(s.b64, window.DEMO_SAMPLES.sr || 16000);
  return { samples, meta: s };
}
function loadDemoCalibration() {
  const d = decodeDemoBase64('cal');
  if (!d) { toast('内置样例缺失'); return; }
  const res = buildProfileFromLabeledAudio(d.samples, d.meta.labels, '内置合成键盘样例');
  if (!res.ok) { toast(res.msg, 4500); return; }
  toast(`样例校准完成：${Object.keys(res.profile.keys).length} 键 / ${res.count} 次敲击模板`);
  renderKeyGrid();
  return res;
}
function loadDemoAudioOnly() {
  const d = decodeDemoBase64('test');
  if (!d) { toast('内置样例缺失'); return; }
  state.ref.pinyin = d.meta.pinyin || '';
  state.ref.chinese = d.meta.chinese || '';
  state.ref.timed = d.meta.times ? d.meta.times.map((t, i) => ({ key: d.meta.labels[i], t })) : null;
  $('#refPinyin').value = state.ref.pinyin;
  $('#refChinese').value = state.ref.chinese;
  $('#refSourceHint').textContent = '已填入内置合成样例真值（19 次敲击 · 拼音与中文）。';
  setAudio(d.samples, 16000, '内置合成键盘样例（4.35s）');
  state.sampleTruth = { ...d.meta };
  const st = $('#sampleTruth');
  st.hidden = false;
  st.innerHTML = `<b>样例真值：</b>按键 <code>${d.meta.pinyin}</code> · 中文「${d.meta.chinese}」· ${d.meta.labels.length} 次敲击（真实时间与标签已保存在样例元数据中，仅用于对比评测）`;
  runAfterAudioLoaded();
}
let sampleBusy = false;
function sampleAll() {
  if (sampleBusy) return;
  sampleBusy = true;
  try {
    const calRes = loadDemoCalibration();
    if (!calRes || !calRes.ok) { sampleBusy = false; return; }
    // switch to classify mode
    setMode('classify');
    loadDemoAudioOnly();
    runTranscribe();
    runCompare(true);
    toast('样例全流程完成：校准 → 检测 → 转录 → 拼音解码 → 对照评测', 3600);
  } catch (e) {
    console.error(e); toast('样例运行失败：' + (e.message || e));
  } finally { sampleBusy = false; }
}
async function loadOriginalKeyboard() {
  const orig = window.DEMO_SAMPLES && window.DEMO_SAMPLES.original;
  if (!orig || !orig.mp3B64) { toast('缺少原视频键盘声样例'); return; }
  try {
    const bin = atob(orig.mp3B64); const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const s16 = await decodeAudioDataTo16k(bytes.buffer);
    state.ref = { pinyin: '', chinese: '', timed: null };
    $('#refPinyin').value = ''; $('#refChinese').value = '';
    $('#refSourceHint').textContent = '原视频键盘声没有标签真值，适合用「免校准聚类」探索重复敲击结构。';
    setAudio(s16, 16000, '原视频键盘原声（28.51s · 无标签）');
    state.sampleTruth = null; $('#sampleTruth').hidden = true;
    setMode('cluster');
    runTranscribe();
    toast(`已载入原视频键盘声：检测到 ${state.events.length} 次敲击，聚类为 ${state.clusterInfo.clusters.length} 类；注意 6.7–7.0s 处模式`, 4200);
  } catch (e) { console.error(e); toast('原视频音频解码失败：' + (e.message || e)); }
}

/* ---------------- Mode / after audio ---------------- */
function setMode(mode) {
  state.mode = mode;
  $$('.seg-tab').forEach(t => t.classList.toggle('active', t.dataset.mode === mode));
}
function runAfterAudioLoaded() {
  const hasEvents = state.events.length > 0;
  if (hasEvents && state.mode === 'classify' && state.profile) {
    runTranscribe();
    if (state.ref.pinyin) runCompare(true);
  } else if (hasEvents && (state.mode === 'cluster' || !state.profile)) {
    if (state.mode !== 'cluster' && !state.profile) {
      // auto switch to cluster if no profile
      setMode('cluster');
    }
    if (state.mode === 'cluster') { runTranscribe(); }
  }
}

/* ---------------- Evaluation ---------------- */
function normalizeLetters(s) { return (s || '').toLowerCase().replace(/[^a-z ]/g, ''); }
function levenshteinAlign(a, b) {
  // returns ops between ref a and pred b: eq/sub/del/ins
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
  $('#mCountSub').textContent = '预测 vs 真实';
  $('#alignBox').innerHTML = '<div class="empty">跑完对比后会在这里显示逐键对齐</div>';
  $('#confusionBox').innerHTML = '<div class="empty">没有误识别或尚未评测</div>';
  const c = $('#waveTimeline'); if (c) { const f = getDprCanvas(c); if (f) { f.ctx.fillStyle = 'rgba(180,205,225,0.35)'; f.ctx.font = '600 13px "Microsoft YaHei UI",sans-serif'; f.ctx.fillText('等待评测', 14, f.h / 2); } }
  state.lastCompare = null;
}
function runCompare(scroll = false) {
  // sync reference inputs
  state.ref.pinyin = $('#refPinyin').value;
  state.ref.chinese = $('#refChinese').value;
  let refPy = normalizeLetters(state.ref.pinyin);
  const refZh = state.ref.chinese.trim();
  if (!refPy && refZh) {
    refPy = chineseToPinyin(refZh);
    if (refPy) { $('#refPinyin').value = refPy; state.ref.pinyin = refPy; }
  }
  if (!refPy) { toast('请填写参考真值（真实输入的拼音按键或中文文本）'); return; }
  if (!state.transcripts && state.mode === 'classify') { runTranscribe(); }
  const predRaw = state.mode === 'cluster' ? currentLetterString() : (state.transcripts ? currentLetterString() : '');
  if (!predRaw) { toast('请先生成转录结果'); return; }
  // for classify: strip '?'? Keep '?' as unknown char substituted against ref; treat as non-matching char.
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
  const tl = parseFloat($('#sldThresh').value) / 100;
  let confCount = 0, errCount = 0;
  if (state.transcripts) for (const t of state.transcripts) { if ((t.manual != null ? t.manual : t.pred) !== '?') { confCount++; } }
  if (state.transcripts) for (const t of state.transcripts) { const p = t.manual != null ? t.manual : t.pred; if (!(p !== '?' && t.score >= tl)) errCount++; }
  $('#mAcc').textContent = (acc * 100).toFixed(1) + '%';
  $('#mAccSub').textContent = `${eq} 正确 / ${Math.max(nRef, nPred)} 长度`;
  $('#mPrec').textContent = (prec * 100).toFixed(1) + '%';
  $('#mRec').textContent = (rec * 100).toFixed(1) + '%';
  $('#mEdit').textContent = `${align.dist}（替${sub} 漏${del} 多${ins}）`;
  $('#mCount').textContent = `${nPred} : ${nRef}`;
  $('#mCountSub').textContent = `${(state.transcripts || []).filter(t => (t.manual != null ? t.manual : t.pred) === '?').length} 个未识别`;
  // alignment display
  const box = $('#alignBox');
  let html = '';
  for (const op of align.ops) {
    if (op.type === 'eq') html += `<span class="al-st al-eq">${op.ref === ' ' ? '␣' : op.ref}</span>`;
    else if (op.type === 'sub') html += `<span class="al-st al-sub" title="真值 ${dispKey(op.ref)} → 识别 ${dispKey(op.pred)}">${op.ref === ' ' ? '␣' : op.ref}→${op.pred === ' ' ? '␣' : op.pred}</span>`;
    else if (op.type === 'del') html += `<span class="al-st al-del" title="漏检">${op.ref === ' ' ? '␣' : op.ref}</span>`;
    else if (op.type === 'ins') html += `<span class="al-st al-ins" title="多检">${op.pred === ' ' ? '␣' : op.pred}</span>`;
  }
  box.innerHTML = html || '<div class="empty">序列为空</div>';
  // confusion
  const conf = new Map();
  align.ops.forEach(o => {
    if (o.type === 'sub') {
      const k = `${dispKey(o.ref)}→${dispKey(o.pred)}`;
      conf.set(k, (conf.get(k) || 0) + 1);
    }
  });
  const confBox = $('#confusionBox');
  if (!conf.size) confBox.innerHTML = '<div class="empty">全对，没有混淆对 🎉</div>';
  else confBox.innerHTML = Array.from(conf.entries()).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([k, v]) => `<div class="conf-row"><b>${k}</b><em>× ${v}</em></div>`).join('');
  // Chinese CER
  const decodedZh = ($('#outChinese').value || '').trim();
  if (refZh && decodedZh) {
    const d = levenshteinPlain(refZh, decodedZh);
    const cer = d / Math.max(refZh.length, decodedZh.length || 1);
    $('#mCer').textContent = (cer * 100).toFixed(1) + '%';
  } else $('#mCer').textContent = '—';
  // timeline
  state.lastCompare = { refPy, pred, align, ops: align.ops, refTimed: state.ref.timed };
  renderTimeline(refPy, pred, align);
  if (scroll) $('#evaluate').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
function renderTimeline(refPy, pred, align) {
  const canvas = $('#waveTimeline');
  const f = getDprCanvas(canvas);
  if (!f) return;
  const { ctx, w, h } = f;
  const ev = state.events;
  if (!ev.length) return;
  const tMax = state.audio ? state.audio.duration : ev[ev.length - 1].time + 0.5;
  const padL = 64, padR = 24, padT = 24, padB = 26;
  const X = t => padL + t / tMax * (w - padL - padR);
  // time grid
  ctx.save();
  const step = tMax > 30 ? 5 : (tMax > 10 ? 2 : (tMax > 4 ? 1 : 0.5));
  ctx.strokeStyle = 'rgba(115,216,232,0.08)'; ctx.fillStyle = 'rgba(150,175,200,0.65)'; ctx.font = '10px Consolas,monospace'; ctx.textAlign = 'center';
  for (let t = 0; t <= tMax + 0.001; t += step) {
    const x = X(t); ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillText(t.toFixed(step < 1 ? 1 : 0) + 's', x, h - 8);
  }
  ctx.restore();
  const laneRefY = padT + 28, lanePredY = h - padB - 32;
  ctx.fillStyle = 'rgba(190,210,230,0.75)'; ctx.font = '600 11px "Microsoft YaHei UI",sans-serif'; ctx.textAlign = 'right';
  ctx.fillText('真实按键', padL - 8, laneRefY + 4);
  ctx.fillText('声学预测', padL - 8, lanePredY + 4);
  // lanes
  ctx.strokeStyle = 'rgba(115,216,232,0.18)';
  ctx.beginPath(); ctx.moveTo(padL, laneRefY); ctx.lineTo(w - padR, laneRefY); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, lanePredY); ctx.lineTo(w - padR, lanePredY); ctx.stroke();
  // predicted lane: color by alignment result for classified mode; cluster mode gray/cyan
  const predColors = new Array(pred.length).fill('#79e1f0');
  if (state.mode === 'classify') {
    align.ops.forEach(o => { if (o.pi >= 0) predColors[o.pi] = o.type === 'eq' ? '#7df0c0' : '#ff7f73'; });
  } else {
    predColors.fill('#ffd08a');
  }
  const evs = state.events;
  evs.forEach((e, i) => {
    const x = X(e.time);
    if (i < pred.length) {
      const col = predColors[i];
      ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.shadowColor = col; ctx.shadowBlur = 6;
      ctx.beginPath(); ctx.moveTo(x, lanePredY - 8); ctx.lineTo(x, lanePredY + 8); ctx.stroke();
      ctx.beginPath(); ctx.arc(x, lanePredY, 3.4, 0, Math.PI * 2); ctx.fill();
      if (evs.length <= 45) {
        ctx.shadowBlur = 0; ctx.font = '700 10px Consolas,monospace'; ctx.textAlign = 'center'; ctx.fillStyle = col;
        ctx.fillText((pred[i] === ' ' ? '␣' : pred[i]).toUpperCase(), x, lanePredY + 22);
      }
      ctx.restore();
    }
  });
  // reference lane from timed data
  const timed = state.ref.timed;
  if (timed && timed.length) {
    // build normalized char list with times
    const units = [];
    for (const u of timed) {
      const k = u.key === '_' ? ' ' : u.key.toLowerCase();
      if (/^[a-z ]$/.test(k)) units.push({ k, t: u.t });
    }
    units.forEach((u, i) => {
      const x = X(u.t);
      ctx.save(); ctx.strokeStyle = 'rgba(255,255,255,0.65)'; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, laneRefY - 10); ctx.lineTo(x, laneRefY + 10); ctx.stroke();
      ctx.setLineDash([]); ctx.fillStyle = '#e8f3fc'; ctx.font = '700 11px Consolas,monospace'; ctx.textAlign = 'center';
      ctx.fillText(u.k === ' ' ? '␣' : u.k.toUpperCase(), x, laneRefY - 14);
      ctx.restore();
    });
  } else if (refPy) {
    // no timing: place evenly along top lane
    const arr = refPy.split('');
    ctx.save(); ctx.fillStyle = 'rgba(232,243,252,0.8)'; ctx.font = '700 11px Consolas,monospace'; ctx.textAlign = 'center';
    const span = w - padL - padR - 40;
    arr.forEach((ch, i) => ctx.fillText(ch === ' ' ? '␣' : ch.toUpperCase(), padL + 20 + (arr.length > 1 ? i / (arr.length - 1) * span : 0), laneRefY - 12));
    ctx.restore();
  }
  $('#timelineCaption').textContent = `绿色=识别正确 · 红色=识别错误 · 紫色=多检 · 黄色=漏检；上方白色虚线为真实敲击时刻（${timed ? '来自实时捕获/样例元数据' : '无时间戳，按序列等距显示'}）。`;
}

/* ---------------- Big file handlers ---------------- */
function handleAudioFile(file) {
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const s16 = await decodeAudioDataTo16k(reader.result);
      if (!s16.length) throw new Error('空音频');
      state.ref = { pinyin: '', chinese: '', timed: null };
      $('#refPinyin').value = ''; $('#refChinese').value = '';
      $('#refSourceHint').textContent = '已上传音频：未自动捕获真实输入，可在上方手动填写真实敲击的拼音串/中文用于对比。';
      state.sampleTruth = null; $('#sampleTruth').hidden = true;
      setAudio(s16, 16000, file.name);
      toast(`已加载 ${file.name}（${(s16.length / SR).toFixed(2)}s），检测到 ${state.events.length} 次敲击`, 3000);
      runAfterAudioLoaded();
    } catch (err) { console.error(err); toast('音频解码失败：' + (err.message || err)); }
  };
  reader.readAsArrayBuffer(file);
}
function exportProfile() {
  if (!state.profile) { toast('还没有校准配置可导出'); return; }
  const data = JSON.stringify(state.profile);
  downloadBlob('keyscribe_profile.json', data, 'application/json');
  toast('已导出校准 JSON');
}
function importProfileFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const p = JSON.parse(reader.result);
      if (!p.version || !p.keys) throw new Error('格式不正确');
      // round template vectors if needed
      setProfile(p, '导入的校准配置');
      toast(`已导入校准配置：${Object.keys(p.keys).length} 个键`);
    } catch (err) { toast('导入失败：' + (err.message || err)); }
  };
  reader.readAsText(file);
}

/* ---------------- Event binding ---------------- */
function bindUI() {
  // hero
  $('#btnSampleAll').addEventListener('click', sampleAll);
  $('#btnTryRec').addEventListener('click', () => { $('#workbench').scrollIntoView({ behavior: 'smooth' }); setTimeout(() => { if (!rec.active) startLiveRecord(); }, 420); });
  $('#btnSampleOriginal').addEventListener('click', loadOriginalKeyboard);

  // workbench audio buttons
  $('#btnRecord').addEventListener('click', () => { if (rec.active) stopLiveRecord(); else startLiveRecord(); });
  $('#btnGenSim')?.addEventListener('click', () => { if (sim.active) stopSimRec(); else startSimRec(); });
  $('#fileAudio').addEventListener('change', e => { const f = e.target.files[0]; if (f) handleAudioFile(f); e.target.value = ''; });
  $('#btnDemoAudio').addEventListener('click', loadDemoAudioOnly);

  // play controls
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
    $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)} s`;
    renderMainWave();
  });

  // waveform interactions
  const wave = $('#waveMain');
  wave.addEventListener('click', e => {
    if (!state.audio) return;
    const rect = wave.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const ratio = clamp(x / rect.width, 0, 1);
    const t = ratio * state.audio.duration;
    // check marker hit
    let hit = -1, bestD = 12;
    state.events.forEach((ev, i) => {
      const ex = ev.time / state.audio.duration * rect.width;
      const d = Math.abs(ex - x);
      if (d < bestD) { bestD = d; hit = i; }
    });
    if (hit >= 0) {
      state.selectedEvent = hit;
      const ev = state.events[hit];
      playSlice(ev.time, 0.18);
      drawFeaturePreview({ v: [Array.from(ensureEventVecs(ev)[1])] });
      renderMainWave();
      const tr = state.transcripts ? state.transcripts[hit] : null;
      const tip = tr ? `#${hit + 1} t=${ev.time.toFixed(3)}s → ${dispKey(tr.pred)} (sim ${tr.score.toFixed(3)}, conf ${(tr.conf * 100).toFixed(0)}%)` : `#${hit + 1} t=${ev.time.toFixed(3)}s amp=${ev.amp.toFixed(3)}`;
      toast(tip, 1800);
    } else {
      state.selectedEvent = -1;
      state.play.offset = t;
      $('#timeReadout').textContent = `${fmtTime(t)} / ${fmtTime(state.audio.duration)} s`;
      $('#seekBar').value = Math.round(ratio * 1000);
      renderMainWave();
    }
  });

  // detection sliders
  const bindSlider = (id, outId, fmt, onInput) => {
    const el = $(id), out = $(outId);
    el.addEventListener('input', () => { out.textContent = fmt(+el.value); onInput && onInput(+el.value); });
  };
  bindSlider('#sldSens', '#outSens', v => (v / 10).toFixed(1), v => {
    state.params.sens = v / 10;
    if (state.audio) runDetection(true);
  });
  bindSlider('#sldDist', '#outDist', v => v + ' ms', v => {
    state.params.minDist = v;
    if (state.audio) runDetection(true);
  });
  bindSlider('#sldProm', '#outProm', v => (v / 100).toFixed(2), v => {
    state.params.prom = v / 100;
    if (state.audio) runDetection(true);
  });
  bindSlider('#sldThresh', '#outThresh', v => (v / 100).toFixed(2), () => {
    if (state.transcripts) { const th = parseFloat($('#sldThresh').value) / 100; state.transcripts.forEach(t => { t.pred = t.score >= th ? t.key : '?'; }); renderClassifyResult(th); }
  });
  bindSlider('#sldCluster', '#outCluster', v => (v / 100).toFixed(2), () => {
    if (state.mode === 'cluster' && state.events.length) { runTranscribe(); }
  });

  // mode tabs
  $$('.seg-tab').forEach(t => t.addEventListener('click', () => {
    setMode(t.dataset.mode);
    if (!state.audio || !state.events.length) return;
    if (state.mode === 'classify' && !state.profile) { toast('先校准或载入样例校准'); return; }
    runTranscribe();
  }));

  // transcript controls
  $('#btnTranscribe').addEventListener('click', runTranscribe);
  $('#btnDemoCal').addEventListener('click', loadDemoCalibration);
  $('#btnDemoCal2').addEventListener('click', () => { loadDemoCalibration(); $('#workbench').scrollIntoView({ behavior: 'smooth' }); });
  $('#btnGoCal').addEventListener('click', () => $('#calibrate').scrollIntoView({ behavior: 'smooth' }));
  $('#btnCopyLetters').addEventListener('click', () => { const v = $('#outLetters').value; if (v) navigator.clipboard?.writeText(v).then(() => toast('已复制字母串'), () => toast('复制失败')); });
  $('#btnCopyZh').addEventListener('click', () => { const v = $('#outChinese').value; if (v) navigator.clipboard?.writeText(v).then(() => toast('已复制中文'), () => toast('复制失败')); });
  $('#btnUseAsRef').addEventListener('click', () => {
    const v = $('#outLetters').value; if (!v) { toast('没有字母串'); return; }
    $('#refPinyin').value = v; state.ref.pinyin = v;
    const zh = $('#outChinese').value; if (zh && !$('#refChinese').value) $('#refChinese').value = zh;
    runCompare(false); toast('已填入参考真值并更新对比');
  });
  $('#btnDownloadTxt').addEventListener('click', () => {
    const txt = `KeyScribe 转录结果\n按键：${$('#outLetters').value}\n中文：${$('#outChinese').value}\n音频：${state.audio ? state.audio.name : ''} (${state.audio ? state.audio.duration.toFixed(2) : 0}s)\n`;
    downloadBlob('keyscribe_transcript.txt', txt, 'text/plain;charset=utf-8');
  });
  $('#btnDownloadJson').addEventListener('click', () => {
    const obj = {
      audio: state.audio ? { name: state.audio.name, duration: state.audio.duration } : null,
      params: state.params,
      letters: $('#outLetters').value, chinese: $('#outChinese').value,
      events: state.events.map((ev, i) => {
        const t = state.transcripts ? state.transcripts[i] : null;
        return { i: i + 1, time: +ev.time.toFixed(4), pred: t ? (t.manual != null ? t.manual : t.pred) : (state.clusterInfo ? clusterLabel(state.clusterInfo.seq[i]) : '?'), score: t ? +t.score.toFixed(4) : null, conf: t ? +t.conf.toFixed(4) : null };
      }),
      compare: state.lastCompare ? { acc: $('#mAcc').textContent, edit: $('#mEdit').textContent, cer: $('#mCer').textContent } : null,
    };
    downloadBlob('keyscribe_result.json', JSON.stringify(obj, null, 2), 'application/json');
  });

  // calibration buttons
  $('#btnCalStart').addEventListener('click', startCalibration);
  $('#btnCalSkip').addEventListener('click', skipCalKey);
  $('#btnCalRedo').addEventListener('click', redoCalKey);
  $('#btnCalStop').addEventListener('click', finishCalibration);
  $('#btnCalClear').addEventListener('click', () => {
    if (cal.active) finishCalibration();
    cal.pendingImportSamples = null;
    setProfile(null, '');
    localStorage.removeItem(LS_PROFILE);
    setCalPrompt('已清空校准', '—', '点击「开始校准」或「载入样例校准」重新建立模板。');
    updateCalDots(0);
    toast('已清空校准配置');
  });
  $('#fileCalAudio').addEventListener('change', e => { const f = e.target.files[0]; if (f) handleCalAudioFile(f); e.target.value = ''; });
  $('#btnCalImportRun').addEventListener('click', runCalImport);
  $('#btnExportProfile').addEventListener('click', exportProfile);
  $('#fileProfile').addEventListener('change', e => { const f = e.target.files[0]; if (f) importProfileFile(f); e.target.value = ''; });

  // eval buttons
  $('#btnCompare').addEventListener('click', () => runCompare(false));
  $('#btnUseDecodedAsRef').addEventListener('click', () => {
    if (!$('#outLetters').value) { toast('没有可用的解码结果'); return; }
    $('#refPinyin').value = $('#outLetters').value;
    $('#refChinese').value = $('#outChinese').value;
    runCompare(false);
  });
  $('#refPinyin').addEventListener('input', () => { state.ref.pinyin = $('#refPinyin').value; });
  $('#refChinese').addEventListener('input', () => { state.ref.chinese = $('#refChinese').value; });

  // resize
  let rt;
  window.addEventListener('resize', () => {
    clearTimeout(rt); rt = setTimeout(() => { renderMainWave(); if (state.lastCompare) renderTimeline(state.lastCompare.refPy, state.lastCompare.pred, state.lastCompare.align); }, 120);
  });
  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); $('#refPinyin').focus(); }
  });
  startLiveKeyCapture();
}

/* ---------------- Init ---------------- */
function init() {
  initPinyinDict();
  bindUI();
  // render keygrid initial
  renderKeyGrid();
  // load saved profile
  const saved = loadProfileFromStorage();
  if (saved) { setProfile(saved, '本地已保存校准'); }
  else { updateModelUI(''); }
  renderMainWave();
  updateDetStats();
  updateBadge();
  // initial empty timeline
  clearEvaluation();
  // initial calibrate prompt
  setCalPrompt('准备校准', 'A', '点击下方「开始校准」，按提示依次敲击 a → z → 空格，每个键连续敲 3 下，间隔约 0.3 秒。');
  // if no saved profile show a subtle hint
  $('#calLOO').textContent = '留一验证：—';
}
document.addEventListener('DOMContentLoaded', init);

})();
