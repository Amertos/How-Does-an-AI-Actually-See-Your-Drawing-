// Tiny Brain - a tiny neural network that guesses X or O from an 8x8 drawing.
// One neuron: score = sum of (pixel * weight), then sigmoid turns it into a probability.
// Training: weight += learning rate * error * pixel

const SIZE = 8;
const CELLS = 64;

// same random numbers every time, so the pretrained brain is the same for everyone
function makeRand(s) {
  return function () {
    s |= 0;
    s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function empty() {
  return new Uint8Array(CELLS);
}

function makeX() {
  const p = empty();
  for (let i = 0; i < SIZE; i++) {
    p[i * SIZE + i] = 1;
    p[i * SIZE + (SIZE - 1 - i)] = 1;
  }
  return p;
}

function makeO() {
  const p = empty();
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const d = Math.hypot(c - 3.5, r - 3.5);
      if (d >= 2.75 && d <= 3.85) p[r * SIZE + c] = 1;
    }
  }
  return p;
}

// move every pixel by dx, dy. pixels that fall off the grid are lost
function shiftPixels(p, dx, dy) {
  const out = empty();
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      if (!p[r * SIZE + c]) continue;
      const nr = r + dy;
      const nc = c + dx;
      if (nr >= 0 && nr < SIZE && nc >= 0 && nc < SIZE) out[nr * SIZE + nc] = 1;
    }
  }
  return out;
}

// make a stroke a bit thicker
function thicken(p, dx, dy) {
  const out = p.slice();
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      if (!p[r * SIZE + c]) continue;
      const nr = r + dy;
      const nc = c + dx;
      if (nr >= 0 && nr < SIZE && nc >= 0 && nc < SIZE) out[nr * SIZE + nc] = 1;
    }
  }
  return out;
}

function addNoise(p, rng) {
  const out = p.slice();
  for (let i = 0; i < CELLS; i++) {
    if (rng() < 0.04) out[i] ^= 1;
  }
  return out;
}

// a slightly messy copy of a clean shape, like a real hand drawing
function makeExample(template, rng) {
  let p = template;
  if (rng() < 0.55) {
    const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    const d = dirs[Math.floor(rng() * 4)];
    p = thicken(p, d[0], d[1]);
  }
  if (rng() < 0.85) p = addNoise(p, rng);
  return p;
}

function newModel() {
  return { w: new Float64Array(CELLS), b: 0 };
}

// score = sum of (pixel * weight) + bias
function score(model, p) {
  let s = model.b;
  for (let i = 0; i < CELLS; i++) {
    if (p[i]) s += model.w[i];
  }
  return s;
}

// chance that the answer is 1 (O for the pretrained brain, B for yours)
function chance(model, p) {
  return sigmoid(score(model, p));
}

// one training step: weight += lr * error * pixel
function learn(model, p, label, lr) {
  const err = label - chance(model, p);
  model.b += lr * err;
  for (let i = 0; i < CELLS; i++) {
    if (p[i]) model.w[i] += lr * err;
  }
}

// pretrain the X / O brain in the browser. takes about 0.1 seconds.
// no bias on this one, so an empty grid is a clean 50 / 50
function pretrain() {
  const rng = makeRand(0xA11CE);
  const data = [];
  for (let i = 0; i < 120; i++) {
    data.push({ pixels: makeExample(makeX(), rng), label: 0 });
    data.push({ pixels: makeExample(makeO(), rng), label: 1 });
  }
  const model = newModel();
  for (let e = 0; e < 120; e++) {
    const lr = 0.06 / (1 + e * 0.01);
    for (let i = data.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = data[i];
      data[i] = data[j];
      data[j] = t;
    }
    for (let i = 0; i < data.length; i++) {
      const ex = data[i];
      const err = ex.label - chance(model, ex.pixels);
      for (let k = 0; k < CELLS; k++) {
        if (ex.pixels[k]) model.w[k] += lr * err;
      }
    }
    for (let k = 0; k < CELLS; k++) model.w[k] *= 0.995;
  }
  return model;
}

// ---------- sound (tiny synth, no audio files) ----------
let soundOn = true;
try { soundOn = localStorage.getItem('tiny-brain-muted') !== '1'; } catch (e) {}

let audio = null;

function beep(freq, dur, type, vol, delay, slideTo) {
  if (!soundOn) return;
  try {
    if (!audio) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audio = new AC();
    }
    if (audio.state === 'suspended') audio.resume();
    const t = audio.currentTime + (delay || 0);
    const osc = audio.createOscillator();
    const gain = audio.createGain();
    osc.type = type || 'sine';
    osc.frequency.setValueAtTime(freq, t);
    if (slideTo) osc.frequency.exponentialRampToValueAtTime(slideTo, t + dur);
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(vol || 0.04, t + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    osc.connect(gain);
    gain.connect(audio.destination);
    osc.start(t);
    osc.stop(t + dur + 0.03);
  } catch (e) {}
}

const notes = [196, 220, 247, 262, 294, 330, 370, 415];

function sClick() { beep(560, 0.05, 'triangle', 0.034); }
function sTick(i, on) {
  const f = notes[Math.floor(i / SIZE)];
  beep(on ? f * 2 : f * 1.5, 0.06, 'sine', on ? 0.032 : 0.026);
}
function sPop() { beep(280, 0.14, 'sine', 0.06, 0, 620); }
function sFlip() {
  beep(520, 0.09, 'triangle', 0.05);
  beep(760, 0.12, 'sine', 0.042, 0.07);
}
function sTrainTick(p) { beep(200 + p * 700, 0.045, 'triangle', 0.018); }
function sDing() {
  beep(660, 0.12, 'sine', 0.05);
  beep(880, 0.16, 'sine', 0.045, 0.09);
  beep(1320, 0.22, 'sine', 0.032, 0.18);
}
function sShift(n) { beep(240 + n * 50, 0.06, 'triangle', 0.035); }

// ---------- page setup ----------
const $ = (id) => document.getElementById(id);

const playPad = $('play-pad');
const xrayPad = $('xray-input');
const breakPad = $('break-pad');
const labPad = $('lab-pad');
const xrayWeights = $('xray-weights');
const labWeights = $('lab-weights');

function fill(el, cls) {
  for (let i = 0; i < CELLS; i++) {
    const d = document.createElement('div');
    d.className = cls;
    el.appendChild(d);
  }
}
fill(playPad, 'cell');
fill(xrayPad, 'cell');
fill(breakPad, 'cell');
fill(labPad, 'cell');
fill(xrayWeights, 'wcell');
fill(labWeights, 'wcell');

// ---------- state ----------
let stage = 1;
let pixels = makeX();   // the drawing shared by steps 1, 2 and 3
let shift = 0;          // step 3: how far the copy is moved right
let draft = empty();    // step 4: what you are drawing right now
let examples = [];      // step 4: saved examples, label 0 = A, 1 = B
let training = false;
let epoch = 0;
let doneMsg = '';

const brain = pretrain();   // the X / O brain
const myBrain = newModel(); // the empty brain you train in step 4

let playLast = null;
let breakLast = null;
let labLast = null;
let pinned = -1;
let hintTimer = 0;
let copyTimer = 0;
let trainId = 0;

// ---------- small helpers ----------
function ink(p) {
  let n = 0;
  for (let i = 0; i < CELLS; i++) n += p[i];
  return n;
}

function pulse(el) {
  el.classList.remove('pulse');
  void el.offsetWidth;
  el.classList.add('pulse');
}

function nudge(el) {
  el.classList.remove('nudge');
  void el.offsetWidth;
  el.classList.add('nudge');
}

function drawPixels(el, p) {
  for (let i = 0; i < CELLS; i++) {
    el.children[i].classList.toggle('on', p[i] === 1);
  }
}

// green = positive weight (votes O / B), red = negative weight (votes X / A)
function drawWeights(el, model) {
  let max = 0.1;
  for (let i = 0; i < CELLS; i++) {
    if (Math.abs(model.w[i]) > max) max = Math.abs(model.w[i]);
  }
  for (let i = 0; i < CELLS; i++) {
    const w = model.w[i];
    const a = 0.1 + 0.85 * Math.sqrt(Math.min(1, Math.abs(w) / max));
    el.children[i].style.background = Math.abs(w) < 1e-6
      ? '#232a35'
      : w > 0
        ? 'rgba(61, 220, 151, ' + a.toFixed(2) + ')'
        : 'rgba(255, 92, 108, ' + a.toFixed(2) + ')';
  }
}

function bars(barA, pctA, barB, pctB, pA, pB) {
  barA.style.width = (pA * 100).toFixed(1) + '%';
  barB.style.width = (pB * 100).toFixed(1) + '%';
  pctA.textContent = Math.round(pA * 100) + '%';
  pctB.textContent = Math.round(pB * 100) + '%';
}

// ---------- drawing on the grid ----------
function cellAt(el, x, y) {
  const r = el.getBoundingClientRect();
  const px = x - r.left;
  const py = y - r.top;
  if (px < 0 || py < 0 || px >= r.width || py >= r.height) return -1;
  const col = Math.min(SIZE - 1, Math.floor(px / r.width * SIZE));
  const row = Math.min(SIZE - 1, Math.floor(py / r.height * SIZE));
  return row * SIZE + col;
}

// all cells on the line from a to b, so fast drags don't leave gaps
function lineCells(a, b) {
  let r = Math.floor(a / SIZE);
  let c = a % SIZE;
  const r1 = Math.floor(b / SIZE);
  const c1 = b % SIZE;
  const out = [a];
  const dr = Math.abs(r1 - r);
  const dc = Math.abs(c1 - c);
  const sr = r < r1 ? 1 : -1;
  const sc = c < c1 ? 1 : -1;
  let err = dc - dr;
  while (r !== r1 || c !== c1) {
    const e2 = 2 * err;
    if (e2 > -dr) { err -= dr; c += sc; }
    if (e2 < dc) { err += dc; r += sr; }
    out.push(r * SIZE + c);
  }
  return out;
}

// drag to draw, tap a lit cell to erase
function allowDraw(el, getPixels, after) {
  let active = false;
  let mode = 1;
  let last = -1;

  function paint(i) {
    const p = getPixels();
    if (p[i] === mode) return;
    p[i] = mode;
    after(i, mode);
  }

  el.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (el.classList.contains('locked')) return;
    e.preventDefault();
    const i = cellAt(el, e.clientX, e.clientY);
    if (i < 0) return;
    try { el.setPointerCapture(e.pointerId); } catch (err) {}
    mode = getPixels()[i] ? 0 : 1;
    active = true;
    last = i;
    paint(i);
  });

  el.addEventListener('pointermove', (e) => {
    if (!active) return;
    const i = cellAt(el, e.clientX, e.clientY);
    if (i < 0) { last = -1; return; }
    if (i === last) return;
    if (last < 0) { last = i; paint(i); return; }
    const path = lineCells(last, i);
    for (let k = 1; k < path.length; k++) paint(path[k]);
    last = i;
  });

  function stop() {
    active = false;
    last = -1;
  }
  el.addEventListener('pointerup', stop);
  el.addEventListener('pointercancel', stop);
  el.addEventListener('lostpointercapture', stop);
  el.addEventListener('contextmenu', (e) => e.preventDefault());
}

// ---------- live readouts ----------
function updatePlay() {
  const pO = chance(brain, pixels);
  const pX = 1 - pO;
  bars($('play-bar-x'), $('play-pct-x'), $('play-bar-o'), $('play-pct-o'), pX, pO);

  const label = $('play-label');
  const conf = $('play-conf');
  const kicker = $('play-kicker');

  if (ink(pixels) === 0) {
    label.textContent = '?';
    label.className = 'big';
    conf.textContent = '–';
    kicker.textContent = 'Draw X or O';
    playLast = null;
    return;
  }

  const o = pO >= 0.5;
  label.textContent = o ? 'O' : 'X';
  label.className = 'big ' + (o ? 'o' : 'x');
  conf.textContent = Math.round((o ? pO : pX) * 100) + '%';
  kicker.textContent = 'The AI guesses';
  if (playLast !== null && playLast !== o) {
    pulse($('play-verdict'));
    if (stage === 1) sFlip();
  }
  playLast = o;
}

function updateXray() {
  const pO = chance(brain, pixels);
  bars($('xray-bar-x'), $('xray-pct-x'), $('xray-bar-o'), $('xray-pct-o'), 1 - pO, pO);

  const s = score(brain, pixels);
  const el = $('xray-score');
  if (Math.abs(s) < 0.005) {
    el.textContent = '0.00';
    el.className = '';
  } else {
    el.textContent = (s < 0 ? '−' : '+') + Math.abs(s).toFixed(2);
    el.className = s > 0 ? 'pos' : 'neg';
  }
}

function updateBreak() {
  const moved = shiftPixels(pixels, shift, 0);
  const baseO = chance(brain, pixels);
  const curO = chance(brain, moved);
  bars($('break-bar-x'), $('break-pct-x'), $('break-bar-o'), $('break-pct-o'), 1 - curO, curO);

  $('break-shift-label').textContent = '+' + shift + ' px';
  $('break-slider-val').textContent = shift + ' px';

  const label = $('break-label');
  const conf = $('break-conf');
  const kicker = $('break-kicker');

  if (ink(moved) === 0) {
    label.textContent = '?';
    label.className = 'big';
    conf.textContent = '–';
    kicker.textContent = ink(pixels) === 0 ? 'Draw in step 1 first' : 'Pixels left the grid';
  } else {
    const o = curO >= 0.5;
    label.textContent = o ? 'O' : 'X';
    label.className = 'big ' + (o ? 'o' : 'x');
    conf.textContent = Math.round((o ? curO : 1 - curO) * 100) + '%';
    kicker.textContent = 'Now it guesses';
  }

  if (ink(pixels) > 0) {
    const o = baseO >= 0.5;
    const txt = (o ? 'O ' : 'X ') + Math.round((o ? baseO : 1 - baseO) * 100) + '%';
    $('break-before').textContent = (shift === 0 ? 'At its original spot: ' : 'Before the shift: ') + txt + '.';
  } else {
    $('break-before').textContent = 'Nothing drawn yet. Go back to step 1 and draw a shape.';
  }

  const cur = ink(moved) === 0 ? null : (curO >= 0.5 ? 1 : 0);
  if (cur !== null && breakLast !== null && cur !== breakLast && shift > 0) pulse($('break-verdict'));
  breakLast = cur;
}

// ---------- sandbox (step 4) ----------
function trained() {
  if (myBrain.b !== 0) return true;
  for (let i = 0; i < CELLS; i++) {
    if (myBrain.w[i] !== 0) return true;
  }
  return false;
}

function updateLab() {
  const pB = chance(myBrain, draft);
  const pA = 1 - pB;
  bars($('lab-bar-a'), $('lab-pct-a'), $('lab-bar-b'), $('lab-pct-b'), pA, pB);

  const label = $('lab-label');
  const conf = $('lab-conf');
  const kicker = $('lab-kicker');

  if (ink(draft) === 0) {
    label.textContent = '?';
    label.className = 'big';
    conf.textContent = '–';
    kicker.textContent = 'Your model guesses';
    labLast = null;
    return;
  }

  const b = pB >= 0.5;
  label.textContent = b ? 'B' : 'A';
  label.className = 'big ' + (b ? 'b' : 'a');
  conf.textContent = Math.round((b ? pB : pA) * 100) + '%';
  kicker.textContent = trained() ? 'Your model guesses' : 'Untrained: 50 / 50';
  if (labLast !== null && labLast !== b && stage === 4) pulse($('lab-verdict'));
  labLast = b;
}

function count(label) {
  let n = 0;
  for (const ex of examples) {
    if (ex.label === label) n++;
  }
  return n;
}

function canTrain() {
  return count(0) >= 2 && count(1) >= 2;
}

function hintText() {
  if (training) return 'Learning… round ' + epoch + ' of 130.';
  const a = count(0);
  const b = count(1);
  if (a < 2 || b < 2) {
    if (a < 2 && b < 2) return 'Add 2+ examples of A and B to start.';
    if (a < 2) return 'Add ' + (2 - a) + ' more example' + (2 - a > 1 ? 's' : '') + ' of A.';
    return 'Add ' + (2 - b) + ' more example' + (2 - b > 1 ? 's' : '') + ' of B.';
  }
  if (doneMsg) return doneMsg;
  if (trained()) return 'Ready. Draw to test it, or press Train again.';
  return 'Ready. Press Train to teach the model.';
}

function clearHintWarn() {
  clearTimeout(hintTimer);
  $('lab-hint').classList.remove('warn');
}

function flashHint(text) {
  if (training) return;
  const hint = $('lab-hint');
  clearTimeout(hintTimer);
  hint.classList.add('warn');
  hint.textContent = text;
  hintTimer = setTimeout(() => {
    hint.classList.remove('warn');
    updateLabControls();
  }, 1900);
}

function updateLabControls() {
  const a = count(0);
  const b = count(1);
  $('count-a').textContent = a;
  $('count-b').textContent = b;
  $('save-a').disabled = training || a >= 10;
  $('save-b').disabled = training || b >= 10;
  $('train-btn').disabled = training || !canTrain();
  $('train-btn').textContent = training ? 'Training…' : 'Train';
  $('lab-clear').disabled = training;
  $('lab-reset').disabled = training;
  labPad.classList.toggle('locked', training);
  const hint = $('lab-hint');
  if (!hint.classList.contains('warn')) hint.textContent = hintText();
}

function renderExamples() {
  for (let label = 0; label < 2; label++) {
    const list = label === 0 ? $('ex-a') : $('ex-b');
    list.innerHTML = '';
    let n = 0;
    for (const ex of examples) {
      if (ex.label !== label) continue;
      n++;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ex-thumb' + (ex.fresh ? ' new' : '');
      b.title = 'Remove this example';
      for (let k = 0; k < CELLS; k++) {
        const s = document.createElement('span');
        if (ex.pixels[k]) s.className = 'on';
        b.appendChild(s);
      }
      b.onclick = () => removeExample(ex);
      list.appendChild(b);
      ex.fresh = false;
    }
    if (n === 0) {
      const e = document.createElement('span');
      e.className = 'ex-empty';
      e.textContent = 'none yet';
      list.appendChild(e);
    }
  }
  $('count-a').textContent = count(0);
  $('count-b').textContent = count(1);
}

function saveExample(label) {
  if (training) return;
  if (ink(draft) === 0) {
    flashHint('Draw something first, then save it.');
    nudge(labPad);
    return;
  }
  if (count(label) >= 10) {
    flashHint('Max 10 examples per class. Tap one to remove it.');
    return;
  }
  examples.push({ label: label, pixels: draft.slice(), fresh: true });
  draft = empty();
  doneMsg = '';
  clearHintWarn();
  drawPixels(labPad, draft);
  renderExamples();
  updateLab();
  updateLabControls();
  sPop();
}

function removeExample(ex) {
  if (training) return;
  examples = examples.filter((e) => e !== ex);
  doneMsg = '';
  clearHintWarn();
  renderExamples();
  updateLab();
  updateLabControls();
}

function resetLabModel() {
  trainId++;
  training = false;
  epoch = 0;
  doneMsg = '';
  myBrain.w.fill(0);
  myBrain.b = 0;
  clearHintWarn();
  drawWeights(labWeights, myBrain);
  updateLab();
  updateLabControls();
}

function startTraining() {
  if (training) return;
  if (!canTrain()) {
    flashHint('Add 2+ examples of A and B first.');
    return;
  }
  clearHintWarn();
  training = true;
  epoch = 0;
  doneMsg = '';
  const id = ++trainId;
  updateLabControls();

  function step() {
    if (id !== trainId) return;
    for (const ex of examples) learn(myBrain, ex.pixels, ex.label, 0.12);
    epoch++;
    drawWeights(labWeights, myBrain);
    updateLab();
    if (epoch % 4 === 0) sTrainTick(epoch / 130);
    $('lab-hint').textContent = hintText();
    if (epoch < 130) {
      requestAnimationFrame(step);
      return;
    }
    training = false;
    doneMsg = 'Trained for 130 rounds on ' + examples.length + ' examples. Now draw to test it.';
    updateLabControls();
    updateLab();
    sDing();
    $('finale').hidden = false;
  }
  requestAnimationFrame(step);
}

async function copyLink() {
  const btn = $('share-btn');
  let ok = false;
  try {
    await navigator.clipboard.writeText(location.href);
    ok = true;
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = location.href;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { ok = document.execCommand('copy'); } catch (err) {}
    ta.remove();
  }
  btn.textContent = ok ? 'Link copied!' : 'Copy this page URL';
  if (ok) sDing();
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { btn.textContent = 'Copy link'; }, 2200);
}

// ---------- shared drawing (steps 1-3) ----------
function renderShared() {
  drawPixels(playPad, pixels);
  drawPixels(xrayPad, pixels);
  drawPixels(breakPad, shiftPixels(pixels, shift, 0));
  updatePlay();
  updateXray();
  updateBreak();
}

function onSharedPaint(i, v) {
  renderShared();
  sTick(i, v);
}

function onDraftPaint(i, v) {
  drawPixels(labPad, draft);
  updateLab();
  sTick(i, v);
}

// ---------- weight inspector (step 2) ----------
function markWeight(i) {
  for (let k = 0; k < CELLS; k++) {
    xrayWeights.children[k].classList.toggle('pick', k === i);
  }
}

function showWeight(i) {
  const w = brain.w[i];
  const r = Math.floor(i / SIZE) + 1;
  const c = (i % SIZE) + 1;
  const abs = Math.abs(w);
  const kind = abs < 0.03 ? 'almost neutral' : (w > 0 ? 'pushes toward O' : 'pushes toward X');
  const num = abs < 0.005 ? '0.00' : (w < 0 ? '−' : '+') + abs.toFixed(2);
  $('xray-inspect').textContent = 'Row ' + r + ', column ' + c + ' · weight ' + num + ' · ' + kind + '.';
}

function resetInspector() {
  pinned = -1;
  markWeight(-1);
  $('xray-inspect').textContent = 'Tap a weight to see its number.';
}

xrayWeights.addEventListener('pointerdown', (e) => {
  if (e.pointerType === 'mouse' && e.button !== 0) return;
  e.preventDefault();
  const i = cellAt(xrayWeights, e.clientX, e.clientY);
  if (i < 0) return;
  pinned = i;
  markWeight(i);
  showWeight(i);
  sClick();
});

xrayWeights.addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch') return;
  const i = cellAt(xrayWeights, e.clientX, e.clientY);
  if (i < 0) return;
  markWeight(i);
  showWeight(i);
});

xrayWeights.addEventListener('pointerleave', () => {
  if (pinned >= 0) {
    markWeight(pinned);
    showWeight(pinned);
  } else {
    markWeight(-1);
    $('xray-inspect').textContent = 'Tap a weight to see its number.';
  }
});

// ---------- buttons ----------
function setShift(n) {
  shift = Math.max(0, Math.min(3, Math.round(n)));
  $('break-slider').value = shift;
  drawPixels(breakPad, shiftPixels(pixels, shift, 0));
  updateBreak();
}

$('play-preset-x').onclick = () => { pixels = makeX(); renderShared(); };
$('play-preset-o').onclick = () => { pixels = makeO(); renderShared(); };
$('play-clear').onclick = () => { pixels = empty(); renderShared(); };

$('break-shift-btn').onclick = () => { setShift(2); sPop(); };
$('break-reset').onclick = () => { if (shift !== 0) sPop(); setShift(0); };
$('break-slider').oninput = (e) => { setShift(Number(e.target.value)); sShift(shift); };

$('save-a').onclick = () => saveExample(0);
$('save-b').onclick = () => saveExample(1);
$('lab-clear').onclick = () => {
  if (training) return;
  draft = empty();
  drawPixels(labPad, draft);
  updateLab();
};
$('train-btn').onclick = startTraining;
$('lab-reset').onclick = resetLabModel;
$('share-btn').onclick = copyLink;

// soft click for every button
document.addEventListener('click', (e) => {
  const b = e.target.closest ? e.target.closest('button') : null;
  if (b && !b.disabled) sClick();
});

// ---------- mute ----------
function renderMute() {
  $('mute-btn').textContent = soundOn ? 'Sound: on' : 'Sound: off';
}
$('mute-btn').onclick = () => {
  soundOn = !soundOn;
  try { localStorage.setItem('tiny-brain-muted', soundOn ? '0' : '1'); } catch (e) {}
  renderMute();
};

// ---------- step navigation ----------
function goTo(n) {
  stage = n;
  document.querySelectorAll('.stage').forEach((s) => {
    s.hidden = Number(s.dataset.stage) !== n;
  });
  document.querySelectorAll('.step').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.goto) === n);
  });

  if (n === 1) {
    drawPixels(playPad, pixels);
    updatePlay();
  } else if (n === 2) {
    drawPixels(xrayPad, pixels);
    drawWeights(xrayWeights, brain);
    updateXray();
  } else if (n === 3) {
    $('break-slider').value = shift;
    drawPixels(breakPad, shiftPixels(pixels, shift, 0));
    updateBreak();
  } else if (n === 4) {
    drawPixels(labPad, draft);
    drawWeights(labWeights, myBrain);
    updateLab();
    updateLabControls();
  }

  const nav = document.querySelector('.steps');
  if (nav && nav.getBoundingClientRect().top < 0) {
    nav.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

document.querySelectorAll('[data-goto]').forEach((b) => {
  b.onclick = () => goTo(Number(b.dataset.goto));
});

// ---------- reset everything ----------
function resetAll() {
  trainId++;
  clearTimeout(hintTimer);
  clearTimeout(copyTimer);

  training = false;
  epoch = 0;
  doneMsg = '';
  pixels = makeX();
  shift = 0;
  draft = empty();
  examples = [];
  myBrain.w.fill(0);
  myBrain.b = 0;

  playLast = null;
  breakLast = null;
  labLast = null;

  $('break-slider').value = '0';
  $('finale').hidden = true;
  $('share-btn').textContent = 'Copy link';
  resetInspector();

  renderExamples();
  drawWeights(labWeights, myBrain);
  renderShared();
  drawPixels(labPad, draft);
  updateLab();
  updateLabControls();
  goTo(1);
}
$('reset-all').onclick = resetAll;

// ---------- start ----------
allowDraw(playPad, () => pixels, onSharedPaint);
allowDraw(xrayPad, () => pixels, onSharedPaint);
allowDraw(labPad, () => draft, onDraftPaint);

renderMute();
renderExamples();
drawWeights(xrayWeights, brain);
drawWeights(labWeights, myBrain);
renderShared();
updateLab();
updateLabControls();
goTo(1);
