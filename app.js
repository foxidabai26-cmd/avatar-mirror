// Avatar Mirror — 实时全身形象替换（纯前端，所有画面处理都在手机本地完成，不上传照片/视频）
// 算法：MediaPipe Pose（33 关键点）+ 自拍多类分割（人物抠像）+ 上传照片的 2D TPS 变形
// 渲染出的每个像素都来自上传照片（头发/衣服/肤色等外观来自照片），关节位置跟随真人姿态。

import { FilesetResolver, PoseLandmarker, ImageSegmenter } from './vendor/mediapipe/vision_bundle.mjs';

const $ = (s) => document.querySelector(s);
const view = $('#view');
const ctx = view.getContext('2d', { willReadFrequently: true });
const cam = $('#cam');
const statusEl = $('#status');
const fileInput = $('#file');
const startBtn = $('#start');
const compareBtn = $('#compare');
const mirrorEl = $('#mirror');
const skeletonEl = $('#skeleton');
const emptyHint = $('#emptyHint');
const fpsBadge = $('#fpsBadge');
const stage = $('#stage');
const toast = $('#toast');

const MAX_DIM = 540;          // 上传照片处理分辨率上限（最长边）
const GRID_STEP = 4;          // TPS 场网格步长（像素）
const NUM_LM = 33;
const CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [28, 30], [30, 32],
  [0, 11], [0, 12], [0, 7], [0, 8], [7, 11], [8, 12]
];

let poseImage = null, poseVideo = null, segmenter = null;
let modelsReady = false;
let modelError = null;
let modelsReadyPromise = null;

let srcW = 0, srcH = 0;
let srcRGBA = null;            // Uint8ClampedArray W*H*4
let srcAlpha = null;           // Uint8Array W*H
let srcPts = null;             // [{x,y,vis}] 33
let srcCenter = null, srcTorso = 0;
let sourceReady = false;

let running = false;
let stream = null;
let raf = 0;
let lastProc = 0;
let smooth = null;             // Float32Array(66)
let lastPoseAt = 0;
let poseSeen = false;
let fullBodySeen = false;
let frameCount = 0, fpsT = 0, framesThisSecond = 0;
let lastStatusUpdate = 0;
let detectErrorShown = false;

let outImg = null;             // ImageData for view
let mapX = null, mapY = null, gw = 0, gh = 0;
let staticReady = false;

function setStatus(text) { statusEl.textContent = text; }

let toastTimer = 0;
function showToast(msg, isError = false) {
  toast.textContent = msg;
  toast.hidden = false;
  toast.className = 'toast' + (isError ? ' err' : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, 5200);
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

async function initModels() {
  if (modelsReady) return;
  const vision = await FilesetResolver.forVisionTasks('./vendor/mediapipe/wasm');
  const poseBase = { modelAssetPath: './models/pose_landmarker_lite.task', delegate: 'GPU' };
  const poseOpts = {
    numPoses: 1, minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4
  };
  async function makePose(runningMode) {
    try {
      return await PoseLandmarker.createFromOptions(vision, { baseOptions: { ...poseBase, delegate: 'GPU' }, runningMode, ...poseOpts });
    } catch (e) {
      console.warn('Pose GPU delegate failed, falling back to CPU:', e);
      return await PoseLandmarker.createFromOptions(vision, { baseOptions: { ...poseBase, delegate: 'CPU' }, runningMode, ...poseOpts });
    }
  }
  poseImage = await makePose('IMAGE');
  poseVideo = await makePose('VIDEO');

  const segBase = { modelAssetPath: './models/selfie_multiclass_256x256.tflite', delegate: 'GPU' };
  const segOpts = { runningMode: 'IMAGE', outputCategoryMask: true, outputConfidenceMasks: false };
  try {
    segmenter = await ImageSegmenter.createFromOptions(vision, { baseOptions: { ...segBase, delegate: 'GPU' }, ...segOpts });
  } catch (e) {
    console.warn('Segmenter GPU delegate failed, falling back to CPU:', e);
    segmenter = await ImageSegmenter.createFromOptions(vision, { baseOptions: { ...segBase, delegate: 'CPU' }, ...segOpts });
  }
  modelsReady = true;
}

// ---------------------------------------------------------------------------
// Source photo loading
// ---------------------------------------------------------------------------

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('图片解码失败')); };
    img.src = url;
  });
}

const REQ_SRC = [0, 11, 12, 23, 24, 25, 26, 27, 28];

async function loadSource(file) {
  if (!modelsReady) {
    setStatus('等待模型加载完成…');
    try { await modelsReadyPromise; } catch (e) { showToast('模型加载失败：' + e.message, true); return; }
  }
  setStatus('正在分析照片：人体姿态 + 人物抠像…');
  emptyHint.hidden = true;
  await new Promise(r => setTimeout(r, 20));

  const img = await loadImageElement(file);
  const scale = Math.min(1, MAX_DIM / Math.max(img.naturalWidth, img.naturalHeight));
  srcW = Math.max(16, Math.round(img.naturalWidth * scale));
  srcH = Math.max(16, Math.round(img.naturalHeight * scale));

  const c = document.createElement('canvas');
  c.width = srcW; c.height = srcH;
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.drawImage(img, 0, 0, srcW, srcH);
  const id = cx.getImageData(0, 0, srcW, srcH);
  const rgba = new Uint8ClampedArray(id.data);
  const alpha = new Uint8Array(srcW * srcH);

  // 1) pose
  let lm = null;
  try {
    const res = poseImage.detect(c);
    if (res && res.landmarks && res.landmarks.length) lm = res.landmarks[0];
  } catch (e) { console.warn('source pose detect error', e); }
  if (!lm) {
    setStatus('');
    showToast('照片里没有识别到人体。请换一张：正面站直、从头顶到脚底完整入镜的全身照。', true);
    return;
  }
  const pts = new Array(NUM_LM);
  for (let i = 0; i < NUM_LM; i++) {
    pts[i] = { x: lm[i].x * srcW, y: lm[i].y * srcH, vis: lm[i].visibility ?? 1 };
  }
  const missing = REQ_SRC.filter(i => (pts[i].vis ?? 0) < 0.3);
  if (missing.length > 0) {
    setStatus('');
    showToast('照片不是完整全身：需要正脸、双肩、胯部、膝盖、双脚都清晰入镜（缺关键点 ' + missing.length + ' 个）。请换一张站直、全身入镜的照片。', true);
    return;
  }

  // 2) segmentation (category mask: 0=background, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others)
  let maskOk = false;
  try {
    const seg = segmenter.segment(c);
    const mask = seg.categoryMask;
    if (mask) {
      const mw = mask.width, mh = mask.height;
      const marr = mask.getAsUint8Array();
      for (let y = 0; y < srcH; y++) {
        const my = Math.min(mh - 1, Math.floor(y * mh / srcH));
        for (let x = 0; x < srcW; x++) {
          const mx = Math.min(mw - 1, Math.floor(x * mw / srcW));
          const v = marr[my * mw + mx];
          if (v !== 0) alpha[y * srcW + x] = 255;
        }
      }
      try { mask.close(); } catch (e) { }
      maskOk = true;
    }
  } catch (e) { console.warn('segmenter error', e); }
  if (!maskOk) {
    // fallback: whole image opaque
    alpha.fill(255);
  }

  srcRGBA = rgba;
  srcAlpha = alpha;
  srcPts = pts;
  srcCenter = bodyCenter(pts);
  srcTorso = distance(mid(srcPts[11], srcPts[12]), mid(srcPts[23], srcPts[24]));
  if (!(srcTorso > 10)) {
    showToast('照片里人体比例异常，请换一张完整的正面全身照。', true);
    return;
  }

  view.width = srcW; view.height = srcH;
  outImg = ctx.createImageData(srcW, srcH);
  gw = Math.ceil(srcW / GRID_STEP) + 1;
  gh = Math.ceil(srcH / GRID_STEP) + 1;
  mapX = new Float32Array(gw * gh);
  mapY = new Float32Array(gw * gh);

  sourceReady = true;
  smooth = null;
  staticReady = false;
  startBtn.disabled = false;
  startBtn.textContent = '▶ 开启摄像头';
  emptyHint.hidden = true;
  renderStatic();
  setStatus('照片已就绪（全身 ✓）· 点“开启摄像头”，请让头顶到脚底完整入镜');
}

function renderStatic() {
  if (!srcRGBA || !srcAlpha) return;
  const out = outImg.data;
  for (let i = 0, n = srcW * srcH; i < n; i++) {
    const a = srcAlpha[i];
    const o = i * 4;
    if (a) {
      out[o] = srcRGBA[o]; out[o + 1] = srcRGBA[o + 1]; out[o + 2] = srcRGBA[o + 2]; out[o + 3] = a;
    } else {
      out[o + 3] = 0;
    }
  }
  ctx.putImageData(outImg, 0, 0);
  staticReady = true;
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

function mid(a, b) { return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }
function distance(a, b) { const dx = a.x - b.x, dy = a.y - b.y; return Math.hypot(dx, dy); }
function bodyCenter(pts) {
  const s = mid(pts[11], pts[12]); const h = mid(pts[23], pts[24]);
  return { x: (s.x + h.x) / 2, y: (s.y + h.y) / 2 };
}

// ---------------------------------------------------------------------------
// Thin-plate-spline inverse mapping: target (live) landmark positions -> source photo coords
// ---------------------------------------------------------------------------

function tpsCoeffs(Q, P) {
  const n = Q.length;
  const N = n + 3;
  const A = new Float64Array(N * N);
  const bx = new Float64Array(N), by = new Float64Array(N);
  for (let i = 0; i < n; i++) {
    const qi = Q[i];
    for (let j = 0; j < n; j++) {
      if (i === j) { A[i * N + j] = 0; continue; }
      const dx = qi.x - Q[j].x, dy = qi.y - Q[j].y;
      const r2 = dx * dx + dy * dy;
      A[i * N + j] = r2 * Math.log(r2 + 1e-9);
    }
    A[i * N + n] = 1; A[i * N + n + 1] = qi.x; A[i * N + n + 2] = qi.y;
  }
  for (let i = 0; i < n; i++) {
    const Pi = P[i];
    bx[i] = Pi.x; by[i] = Pi.y;
    A[n * N + i] = 1;
    A[(n + 1) * N + i] = Q[i].x;
    A[(n + 2) * N + i] = Q[i].y;
  }
  for (let i = 0; i < n; i++) A[i * N + i] += 1e-6;

  for (let col = 0; col < N; col++) {
    let piv = col;
    for (let r = col + 1; r < N; r++) if (Math.abs(A[r * N + col]) > Math.abs(A[piv * N + col])) piv = r;
    if (piv !== col) {
      for (let c = 0; c < N; c++) { const t = A[col * N + c]; A[col * N + c] = A[piv * N + c]; A[piv * N + c] = t; }
      let t = bx[col]; bx[col] = bx[piv]; bx[piv] = t;
      t = by[col]; by[col] = by[piv]; by[piv] = t;
    }
    const pv = A[col * N + col];
    if (Math.abs(pv) < 1e-12) return null;
    for (let r = col + 1; r < N; r++) {
      const f = A[r * N + col] / pv;
      if (f === 0) continue;
      A[r * N + col] = 0;
      for (let c = col + 1; c < N; c++) A[r * N + c] -= f * A[col * N + c];
      bx[r] -= f * bx[col]; by[r] -= f * by[col];
    }
  }
  const wx = new Float64Array(N), wy = new Float64Array(N);
  for (let i = N - 1; i >= 0; i--) {
    let sx = bx[i], sy = by[i];
    for (let c = i + 1; c < N; c++) { sx -= A[i * N + c] * wx[c]; sy -= A[i * N + c] * wy[c]; }
    const pv = A[i * N + i];
    wx[i] = sx / pv; wy[i] = sy / pv;
  }
  return { n, Q, wx, wy, ax: [wx[n], wx[n + 1], wx[n + 2]], ay: [wy[n], wy[n + 1], wy[n + 2]] };
}

function renderWarped() {
  if (!sourceReady || !smooth) return;
  const Q = [], P = [];
  for (let i = 0; i < NUM_LM; i++) {
    const sp = srcPts[i];
    if ((sp.vis ?? 0) < 0.25) continue;
    P.push({ x: sp.x, y: sp.y });
    Q.push({ x: smooth[i * 2], y: smooth[i * 2 + 1] });
  }
  if (Q.length < 8) return;
  const co = tpsCoeffs(Q, P);
  if (!co) return;

  const n = co.n;
  const qx = new Float64Array(n), qy = new Float64Array(n);
  for (let i = 0; i < n; i++) { qx[i] = Q[i].x; qy[i] = Q[i].y; }
  const wx = co.wx, wy = co.wy;
  const ax0 = co.ax[0], ax1 = co.ax[1], ax2 = co.ax[2];
  const ay0 = co.ay[0], ay1 = co.ay[1], ay2 = co.ay[2];

  // evaluate TPS on coarse grid
  for (let gy = 0; gy < gh; gy++) {
    const y = gy * GRID_STEP;
    for (let gx = 0; gx < gw; gx++) {
      const x = gx * GRID_STEP;
      let sx = ax0 + ax1 * x + ax2 * y;
      let sy = ay0 + ay1 * x + ay2 * y;
      for (let i = 0; i < n; i++) {
        const dx = x - qx[i], dy = y - qy[i];
        const r2 = dx * dx + dy * dy;
        const u = r2 * Math.log(r2 + 1e-9);
        sx += wx[i] * u; sy += wy[i] * u;
      }
      const gi = gy * gw + gx;
      mapX[gi] = sx; mapY[gi] = sy;
    }
  }

  const out = outImg.data;
  const W = srcW, H = srcH, invG = 1 / GRID_STEP;
  for (let y = 0; y < H; y++) {
    const fy = y * invG, iy = fy | 0, ty = fy - iy;
    const row0 = iy * gw, row1 = row0 + gw;
    for (let x = 0; x < W; x++) {
      const fx = x * invG, ix = fx | 0, tx = fx - ix;
      const g00 = row0 + ix, g10 = g00 + 1, g01 = row1 + ix, g11 = g01 + 1;
      const sx = (mapX[g00] * (1 - tx) + mapX[g10] * tx) * (1 - ty) + (mapX[g01] * (1 - tx) + mapX[g11] * tx) * ty;
      const sy = (mapY[g00] * (1 - tx) + mapY[g10] * tx) * (1 - ty) + (mapY[g01] * (1 - tx) + mapY[g11] * tx) * ty;
      const o = (y * W + x) * 4;
      if (sx >= 0 && sx < W - 1 && sy >= 0 && sy < H - 1) {
        const sxi = sx | 0, syi = sy | 0;
        const si = syi * W + sxi;
        const a = srcAlpha[si];
        if (a) {
          const s4 = si * 4;
          out[o] = srcRGBA[s4]; out[o + 1] = srcRGBA[s4 + 1]; out[o + 2] = srcRGBA[s4 + 2]; out[o + 3] = a;
        } else { out[o + 3] = 0; }
      } else { out[o + 3] = 0; }
    }
  }
  ctx.putImageData(outImg, 0, 0);
  if (skeletonEl.checked) drawSkeleton();
}

function drawSkeleton() {
  if (!smooth) return;
  ctx.save();
  ctx.lineWidth = Math.max(2, srcW / 180);
  ctx.strokeStyle = 'rgba(56,189,248,.95)';
  ctx.fillStyle = 'rgba(110,231,183,.95)';
  for (const [a, b] of CONNECTIONS) {
    const ax = smooth[a * 2], ay = smooth[a * 2 + 1], bx2 = smooth[b * 2], by2 = smooth[b * 2 + 1];
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx2, by2); ctx.stroke();
  }
  for (let i = 0; i < NUM_LM; i++) {
    ctx.beginPath(); ctx.arc(smooth[i * 2], smooth[i * 2 + 1], Math.max(2, srcW / 260), 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Live camera
// ---------------------------------------------------------------------------

function updateTargets(lm) {
  const vw = cam.videoWidth, vh = cam.videoHeight;
  if (!vw || !vh) return false;
  const us = new Array(NUM_LM);
  const m = mirrorEl.checked;
  let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
  for (let i = 0; i < NUM_LM; i++) {
    const p = lm[i];
    const x = (m ? 1 - p.x : p.x) * vw, y = p.y * vh;
    us[i] = { x, y, vis: p.visibility ?? 1 };
    if (us[i].vis > 0.4) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  }
  for (const k of [11, 12, 23, 24]) if (us[k].vis < 0.35) return false;
  const sh = mid(us[11], us[12]), hp = mid(us[23], us[24]);
  const uc = { x: (sh.x + hp.x) / 2, y: (sh.y + hp.y) / 2 };
  const uTorso = distance(sh, hp);
  if (!(uTorso > 0.025 * Math.min(vw, vh))) return false;
  fullBodySeen = (us[27].vis > 0.25 || us[29].vis > 0.25) && (us[28].vis > 0.25 || us[30].vis > 0.25);
  let s = srcTorso / uTorso;
  // 避免距离过远/检测抖动造成尺度爆炸
  if (!isFinite(s) || s <= 0) return false;
  const raw = new Float32Array(NUM_LM * 2);
  for (let i = 0; i < NUM_LM; i++) {
    if (us[i].vis >= 0.35) {
      raw[i * 2] = srcCenter.x + (us[i].x - uc.x) * s;
      raw[i * 2 + 1] = srcCenter.y + (us[i].y - uc.y) * s;
    } else {
      raw[i * 2] = srcPts[i].x; raw[i * 2 + 1] = srcPts[i].y;
    }
  }
  if (!smooth) smooth = raw.slice();
  else {
    const a = 0.55;
    for (let i = 0; i < smooth.length; i++) smooth[i] += a * (raw[i] - smooth[i]);
  }
  return true;
}

function loop(ts) {
  if (!running) return;
  const now = performance.now();
  if (cam.readyState >= 2 && now - lastProc >= 22) {
    lastProc = now;
    try {
      const res = poseVideo.detectForVideo(cam, now);
      if (res && res.landmarks && res.landmarks.length) {
        if (updateTargets(res.landmarks[0])) {
          renderWarped();
          lastPoseAt = now;
          poseSeen = true;
          frameCount++;
          framesThisSecond++;
        }
      } else {
        poseSeen = false;
      }
      detectErrorShown = false;
    } catch (e) {
      if (!detectErrorShown) { console.error('detectForVideo error', e); detectErrorShown = true; }
    }
    if (now - fpsT >= 600) {
      if (framesThisSecond > 0) fpsBadge.textContent = (framesThisSecond * 1000 / (now - fpsT)).toFixed(0) + ' fps';
      framesThisSecond = 0; fpsT = now;
      if (poseSeen) {
        setStatus(fullBodySeen ? '运行中 · 全身已识别 · 形象会跟着你动' : '只识别到上半身：请退后，让头顶到脚底完整入镜');
      } else {
        setStatus('未检测到人：请站到画面里并让全身入镜（光线要充足）');
      }
    }
  }
  raf = requestAnimationFrame(loop);
}

async function startCamera() {
  if (!sourceReady) return;
  if (running) { stopCamera(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast('浏览器不支持摄像头接口。请使用 HTTPS 链接并用 Chrome/Safari 打开。', true);
    return;
  }
  try {
    setStatus('请求摄像头权限…');
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'user' }, width: { ideal: 720 }, height: { ideal: 1280 }, frameRate: { ideal: 30 } }
    });
  } catch (e) {
    setStatus('');
    showToast('无法打开摄像头：' + (e.name || '') + ' ' + (e.message || '') + '。请检查浏览器权限、是否 HTTPS，或摄像头是否被其他 App 占用。', true);
    return;
  }
  cam.srcObject = stream;
  try { await cam.play(); } catch (e) { console.warn(e); }
  running = true;
  lastProc = 0; smooth = null; poseSeen = false; fullBodySeen = false;
  fpsT = performance.now(); framesThisSecond = 0;
  fpsBadge.hidden = false; fpsBadge.textContent = '-- fps';
  startBtn.textContent = '■ 停止';
  startBtn.classList.add('recording');
  compareBtn.disabled = false;
  setStatus('已开启摄像头 — 请站到画面中，让头顶到脚底完整入镜');
  raf = requestAnimationFrame(loop);
}

function stopCamera() {
  running = false;
  cancelAnimationFrame(raf);
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  cam.srcObject = null;
  startBtn.textContent = '▶ 开启摄像头';
  startBtn.classList.remove('recording');
  compareBtn.disabled = true;
  fpsBadge.hidden = true;
  cam.classList.remove('show');
  stage.classList.remove('stage-compare');
  if (sourceReady) { renderStatic(); setStatus('已停止。点“开启摄像头”可再次开始'); }
}

// ---------------------------------------------------------------------------
// UI events
// ---------------------------------------------------------------------------

fileInput.addEventListener('change', async () => {
  const f = fileInput.files && fileInput.files[0];
  if (!f) return;
  try {
    if (running) stopCamera();
    await loadSource(f);
  } catch (e) {
    console.error(e);
    showToast('处理照片失败：' + e.message, true);
  } finally {
    fileInput.value = '';
  }
});

startBtn.addEventListener('click', startCamera);

function showCompare(show) {
  if (!running) return;
  cam.classList.toggle('show', show);
  stage.classList.toggle('stage-compare', show);
}
compareBtn.addEventListener('pointerdown', (e) => { e.preventDefault(); showCompare(true); try { compareBtn.setPointerCapture(e.pointerId); } catch (_) { } });
['pointerup', 'pointercancel', 'pointerleave'].forEach(ev => compareBtn.addEventListener(ev, () => showCompare(false)));
compareBtn.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('blur', () => showCompare(false));

// PWA service worker (optional)
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => { navigator.serviceWorker.register('./sw.js').catch(() => { }); });
}

// boot
modelsReadyPromise = initModels()
  .then(() => {
    setStatus('模型已就绪 · 上传一张正面全身照开始');
  })
  .catch((e) => {
    console.error(e);
    modelError = e;
    setStatus('模型加载失败：' + e.message);
    showToast('AI 模型加载失败：' + e.message + '。请刷新重试，或检查手机是否能访问本页面资源。', true);
  });
