// ear.js: from a voice to what is left of it inside a hard-of-hearing ear.
//
//   voice ──> room (distance, back turned, next room) ──> TV ──> hearing loss ──> what is left
//
// Two results come out of the same numbers:
//   listen()  the sound itself, passed through a simulated impaired cochlea
//   reach()   for every single sound of the sentence: how much of it was above her hearing line
//
// Sources: ANSI S3.5-1997 (speech intelligibility index), Moore & Glasberg 1993 (loudness recruitment),
// Baer & Moore 1993 (spectral smearing), Bisgaard et al. 2010 and ISO 7029:2017 (hearing losses),
// Barron & Lee 1988 (sound in rooms), Monson et al. 2012 (voice behind the talker), Greenwood 1990 (map of the inner ear).

export const RATE = 24000                       // everything in here runs at 24 000 samples a second
export const HOP = 240                          // one frame every 10 ms
const WIN = 480, NFFT = 1024

// One-third-octave bands of ANSI S3.5-1997, table 3.
//                   160   200   250   315   400   500   630   800  1000  1250  1600  2000  2500  3150  4000  5000  6300  8000 Hz
export const F    = [160,  200,  250,  315,  400,  500,  630,  800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000]
export const IMPORTANCE = [.0083, .0095, .0150, .0289, .0440, .0578, .0653, .0711, .0818, .0844, .0882, .0898, .0868, .0844, .0771, .0527, .0364, .0185]
export const NORMAL = [32.41, 34.48, 34.75, 33.98, 34.59, 34.27, 32.06, 28.30, 25.01, 23.00, 20.15, 17.32, 13.18, 11.55, 9.33, 5.31, 2.59, 1.13] // everyday speech, 1 m, dB per Hz
const RAISED = [33.81, 33.92, 38.98, 38.57, 39.11, 40.15, 38.78, 36.37, 33.86, 31.89, 28.58, 25.32, 22.35, 20.15, 16.78, 11.47, 7.67, 5.07]         // the same people speaking up
export const INNER = [.6, -1.7, -3.9, -6.1, -8.2, -9.7, -10.8, -11.9, -12.5, -13.5, -15.4, -17.7, -21.2, -24.2, -25.9, -23.6, -15.8, -7.1]          // the faintest a healthy ear can use
export const NORMAL_LEVEL = 62.35               // the same everyday speech as one number, dB SPL
const N = F.length, WIDTH = F.map(f => f * (2 ** (1 / 6) - 2 ** (-1 / 6)))
const db = p => 10 * Math.log10(Math.max(p, 1e-20)), pow = d => 10 ** (d / 10), clip = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x))

/** Read a curve given as points [Hz, dB], straight lines on a log-frequency axis, flat outside. */
export function curve(points, f) {
  if (f <= points[0][0]) return points[0][1]
  for (let i = 1; i < points.length; i++) if (f <= points[i][0]) {
    const [a, x] = points[i - 1], [b, y] = points[i]
    return x + (y - x) * Math.log(f / a) / Math.log(b / a)
  }
  return points[points.length - 1][1]
}

// ───────────────────────────────────────────────────────── who is listening

const HZ = [250, 500, 1000, 1500, 2000, 3000, 4000, 6000], pts = (hz, v) => hz.map((h, i) => [h, v[i]])
/** Median hearing loss at a given age, women, ISO 7029:2017 (compared with 18-year-olds). */
const ISO = [[250, 3.98e-4, 2.568], [500, 2.61e-4, 2.708], [1000, 2.21e-4, 2.805], [1500, 2.53e-4, 2.813], [2000, 3.12e-4, 2.792], [3000, 4.88e-4, 2.728], [4000, 7.37e-4, 2.660], [6000, 1.47e-3, 2.539], [8000, 2.53e-3, 2.439]]
export const atAge = age => ISO.map(([f, a, b]) => [f, a * Math.max(0, age - 18) ** b])
export const HEARING = {
  young:    [[250, 0], [8000, 0]],
  age80:    atAge(80),
  moderate: pts(HZ, [35, 35, 40, 45, 50, 55, 60, 65]),   // N3, Bisgaard et al. 2010
  severe:   pts(HZ, [55, 55, 55, 60, 65, 70, 75, 80]),   // N4
}

// ───────────────────────────────────────────────────────── the room

export const ROOM = { volume: 50, rt: .5, door: 1.6, tv: 62.35 }   // m³, s, m², dB SPL at her chair
const BEHIND = [[125, -3.6], [250, -5.1], [500, -5.9], [1000, -6.3], [2000, -13.1], [4000, -18.9], [8000, -26.3]]
/** Energy that arrives per band, compared with the voice one metre in front of the mouth in the open.
 *  Early sound (first 50 ms) helps; late echo blurs. next = she is in the next room, the door is open. */
export function room({ far = 1, back = false, next = false } = {}) {
  const { volume: V, rt: T, door } = ROOM, Q = 2, r = next ? 4 : Math.max(.3, far)
  const echo = 312 * T / V / Q * Math.exp(-.04 * r / T), split = 1 - Math.exp(-.69 / T)
  const through = next ? door / (.161 * V / T) : 1, early = echo * through * (next ? split * split : split), late = echo * through - early
  const direct = F.map(f => next ? 0 : pow(back ? curve(BEHIND, f) : 0) / (r * r))
  return { direct, early, late }
}

// ───────────────────────────────────────────────────────── small signal tools

/** In-place complex FFT, length a power of two. */
export function fft(re, im, inverse) {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, a = (inverse ? 2 : -2) * Math.PI / len, c = new Float64Array(half), s = new Float64Array(half)
    for (let k = 0; k < half; k++) { c[k] = Math.cos(a * k); s[k] = Math.sin(a * k) }
    for (let i = 0; i < n; i += len) for (let k = 0; k < half; k++) {
      const p = i + k, q = p + half, xr = re[q] * c[k] - im[q] * s[k], xi = re[q] * s[k] + im[q] * c[k]
      re[q] = re[p] - xr; im[q] = im[p] - xi; re[p] += xr; im[p] += xi
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n }
}

/** Change the sample rate with a windowed sinc. */
export function resample(x, from, to = RATE) {
  if (from === to) return Float32Array.from(x)
  const step = from / to, cut = Math.min(1, 1 / step) * .97, half = 24 / cut, out = new Float32Array(Math.floor(x.length / step)), L = 512, table = new Float64Array(Math.ceil(half * L) + 2)
  for (let i = 0; i < table.length; i++) { const t = i / L, w = t < half ? .5 + .5 * Math.cos(Math.PI * t / half) : 0; table[i] = (t ? Math.sin(Math.PI * cut * t) / (Math.PI * t) : cut) * w }
  for (let i = 0; i < out.length; i++) {
    const c = i * step, a = Math.max(0, Math.ceil(c - half)), b = Math.min(x.length - 1, Math.floor(c + half)); let s = 0
    for (let j = a; j <= b; j++) s += x[j] * table[Math.round(Math.abs(j - c) * L)]
    out[i] = s
  }
  return out
}

/** The same voice when it speaks up. People do not simply get louder: the middle of the voice grows most, the hiss of an S least. */
export function raised(x) {
  const size = 2 ** Math.ceil(Math.log2(x.length + 2048)), re = new Float64Array(size), im = new Float64Array(size), more = F.map((f, b) => [f, RAISED[b] - NORMAL[b]]); re.set(x); fft(re, im)
  for (let k = 0; k < size; k++) { const g = 10 ** (curve(more, Math.min(k, size - k) * RATE / size) / 20); re[k] *= g; im[k] *= g }
  fft(re, im, true); return Float32Array.from(re.subarray(0, x.length))
}

/** Level of every band in every 10 ms, as power per Hz in digital units, plus the long-term average of the spoken part. */
export function analyse(x) {
  const n = Math.max(1, Math.ceil(x.length / HOP)), e = new Float32Array(n * N), loud = new Float32Array(n), re = new Float64Array(NFFT), im = new Float64Array(NFFT), w = new Float64Array(WIN); let sum = 0
  for (let i = 0; i < WIN; i++) { w[i] = .5 - .5 * Math.cos(2 * Math.PI * (i + .5) / WIN); sum += w[i] * w[i] }
  const df = RATE / NFFT, edge = F.map(f => [f * 2 ** (-1 / 6) / df, f * 2 ** (1 / 6) / df])
  for (let t = 0; t < n; t++) {
    re.fill(0); im.fill(0); const s = t * HOP + HOP / 2 - WIN / 2; let p = 0
    for (let i = 0; i < WIN; i++) { const v = x[s + i] || 0; re[i] = v * w[i]; p += re[i] * re[i] }
    loud[t] = p / sum; fft(re, im)
    for (let b = 0; b < N; b++) {
      const [lo, hi] = edge[b]; let q = 0
      for (let k = Math.floor(lo + .5); k <= Math.floor(hi + .5); k++) q += (re[k] * re[k] + im[k] * im[k]) * Math.max(0, Math.min(hi, k + .5) - Math.max(lo, k - .5))
      e[t * N + b] = 2 * q / (NFFT * sum) / WIDTH[b]
    }
  }
  const peak = Float32Array.from(loud).sort()[Math.floor(.95 * (n - 1))], on = loud.map(p => p > peak * 1e-3 ? 1 : 0), long = new Float64Array(N); let m = 0, level = 0
  for (let t = 0; t < n; t++) if (on[t]) { m++; level += loud[t]; for (let b = 0; b < N; b++) long[b] += e[t * N + b] }
  for (let b = 0; b < N; b++) long[b] /= m || 1
  return { n, e, loud, on, long, level: db(level / (m || 1)) }
}

// ───────────────────────────────────────────────────────── how much of it reaches her

/** ANSI S3.5: the level below which speech is lost in each band, from noise (with its spread upwards) and from the hearing loss. */
export function line(speech, noise, loss) {
  const B = speech.map((e, i) => Math.max(noise[i], e - 24)), C = B.map((b, i) => -80 + .6 * (b + 10 * Math.log10(F[i]) - 6.353))
  return F.map((f, i) => { let z = i ? pow(noise[i]) : pow(B[0]); for (let k = 0; k < i; k++) z += pow(B[k] + 3.32 * C[k] * Math.log10(.89 * f / F[k])); return Math.max(db(z), INNER[i] + loss[i]) })
}
/** The speech intelligibility index itself (0 to 1). Used in the tests, and to check that reach() behaves like it. */
export function sii(speech, noise = F.map(() => -50), loss = F.map(() => 0), importance = IMPORTANCE) {
  const D = line(speech, noise, loss)
  return speech.reduce((s, e, i) => s + importance[i] * clip((e - D[i] + 15) / 30) * clip(1 - (e - NORMAL[i] - 10) / 160), 0)
}

/** What a voice turns into on its way to her chair: per band the useful level, the noise level and her hearing line. */
export function arrive(a, gain, scene, hearing) {
  const { direct, early, late } = room(scene), loss = F.map(f => curve(hearing, f)), lift = pow(gain), tv = scene.tv ? pow(ROOM.tv - NORMAL_LEVEL) : 0
  const useful = F.map((_, b) => direct[b] + early), speech = useful.map((u, b) => db(a.long[b] * lift * u)), noise = F.map((_, b) => db(a.long[b] * lift * late + tv * pow(NORMAL[b]) + 1e-5))
  return { useful, speech, noise, loss, line: line(speech, noise, loss) }
}

/** Level in dB of one piece of a recording, between two band edges in Hz. */
export function strength(a, from, to, lo, hi) {
  const t0 = Math.min(a.n - 1, Math.floor(from * RATE / HOP)), t1 = Math.min(a.n, Math.max(t0 + 1, Math.ceil(to * RATE / HOP))); let p = 0
  for (let t = t0; t < t1; t++) for (let b = 0; b < N; b++) if (F[b] >= lo && F[b] <= hi) p += a.e[t * N + b] * WIDTH[b]
  return db(p / (t1 - t0))
}
/** The index of one single sound: the formula of the standard, applied to the piece of the recording between two moments. */
function index(a, gain, { useful, speech, line: D }, from, to) {
  const t0 = Math.min(a.n - 1, Math.max(0, Math.floor(from * RATE / HOP))), t1 = Math.min(a.n, Math.max(t0 + 1, Math.ceil(to * RATE / HOP))); let got = 0, all = 0
  for (let b = 0; b < N; b++) {
    let p = 0; for (let t = t0; t < t1; t++) p += a.e[t * N + b]
    const e = db(p / (t1 - t0) * useful[b]) + gain; if (e < speech[b] - 15) continue     // this sound has nothing to say in this band
    all += IMPORTANCE[b]; got += IMPORTANCE[b] * clip((e - D[b] + 15) / 30)
  }
  return all ? got / all : 0
}
/** Everything needed to ask how much of a sound reaches her. 1 = as much as a healthy young ear catches one metre away in a quiet room. */
export function reach(a, gain, scene, hearing) {
  const her = arrive(a, gain, scene, hearing), young = arrive(a, gain, { far: 1 }, HEARING.young)
  return { share: (from, to) => { const y = index(a, gain, young, from, to); return y ? Math.min(1, index(a, gain, her, from, to) / y) : 0 }, sii: sii(her.speech, her.noise, her.loss) }
}

/** Greenwood 1990: the inner ear sorts sounds. Where in the spiral is a frequency caught (0 = entrance, 1 = the middle)? And back. */
export const place = f => 1 - Math.log10(f / 165.4 + .88) / 2.1, pitchAt = x => 165.4 * (10 ** (2.1 * (1 - x)) - .88)
/** The frequency at which a healthy ear hears a sound best: the middle one of the values of every 10 ms. Next to a faint
 *  sound there is often a strong vowel, which only pulls the value down, so for faint sounds the page asks for a higher one (q). */
export function pitch(a, gain, from, to, q = .5) {
  const cut = (to - from) * .2, t0 = Math.min(a.n - 1, Math.floor((from + cut) * RATE / HOP)), t1 = Math.min(a.n, Math.max(t0 + 1, Math.ceil((to - cut) * RATE / HOP))), all = []
  for (let t = t0; t < t1; t++) {
    let sum = 0, mean = 0; const over = F.map((_, b) => db(a.e[t * N + b]) + gain - INNER[b]), top = Math.max(...over)
    over.forEach((l, b) => { const w = pow(l - top); sum += w; mean += w * Math.log(F[b]) }); all.push(mean / sum)
  }
  return Math.exp(all.sort((x, y) => x - y)[Math.floor(q * (all.length - .01))])
}

// ───────────────────────────────────────────────────────── what it sounds like

/** Repeatable random numbers, so that the same take always sounds the same. */
export function dice(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 } }

/** The first 50 ms of echo in a room of 5 by 4 by 2.5 metres: every bounce off the walls as [delay in s, strength] (mirror images, Allen & Berkley 1979). */
let bounces = null
function firstEcho() {
  const size = [5, 4, 2.5], you = [.7, 1.4, 1.5], her = [4.6, 2.3, 1.1], way = m => Math.hypot(...m.map((v, i) => v - her[i])), straight = way(you), list = [], both = [0, 1], turns = [-2, -1, 0, 1, 2]
  for (const nx of turns) for (const ny of turns) for (const nz of turns) for (const px of both) for (const py of both) for (const pz of both) {
    const n = [nx, ny, nz], p = [px, py, pz], hits = n.reduce((s, v, i) => s + Math.abs(v) + Math.abs(v - p[i]), 0), far = way(you.map((v, i) => (p[i] ? -v : v) + 2 * n[i] * size[i])), delay = (far - straight) / 343
    if (hits && delay < .05) list.push([delay, .9 ** hits * straight / far])
  }
  return list
}
/** Filter a sound with a per-band power gain (smooth between bands) and add the echo of the room: first single bounces, then a smooth tail. */
function inRoom(x, scene) {
  const { direct, early, late } = room(scene), tail = Math.round(RATE * ROOM.rt), size = 2 ** Math.ceil(Math.log2(x.length + tail)), re = new Float64Array(size), im = new Float64Array(size), hr = new Float64Array(size), hi = new Float64Array(size)
  re.set(x); const rnd = dice(7), cut = Math.round(RATE * .05); let s1 = 0, s2 = 0; bounces ||= firstEcho()
  for (const [t, a] of bounces) hr[Math.round(t * RATE)] += a
  for (let i = Math.round(RATE * .02); i < tail; i++) hr[i] += (rnd() + rnd() + rnd() - 1.5) * .12 * Math.exp(-6.91 * i / tail) * clip((i / RATE - .02) / .03)
  for (let i = 0, was = 0, y = 0; i < tail; i++) { y = hr[i] - was + .975 * y; was = hr[i]; hr[i] = y; if (i < cut) s1 += y * y; else s2 += y * y }      // walls do not boom below 100 Hz
  for (let i = 0; i < tail; i++) hr[i] *= Math.sqrt(i < cut ? early / s1 : late / s2)
  fft(re, im); fft(hr, hi); const gain = F.map((f, b) => [f, db(direct[b])])
  for (let k = 0; k < size; k++) {
    const f = Math.min(k, size - k) * RATE / size, d = direct[0] ? 10 ** (curve(gain, f) / 20) : 0, a = hr[k] + d, b = hi[k], r = re[k]
    re[k] = r * a - im[k] * b; im[k] = r * b + im[k] * a
  }
  fft(re, im, true); return Float64Array.from(re.subarray(0, x.length + Math.round(tail / 2)))
}

/** A stand-in for the television while the real programme is not loaded: a buzzing source through three moving formants, no language at all. */
export function mumble(seconds, seed = 11) {
  const n = Math.round(seconds * RATE), y = new Float64Array(n), rnd = dice(seed), st = [0, 0, 0, 0, 0, 0]; let phase = 0, left = 0, f = [500, 1500, 2500], goal = f, amp = 0, hush = 0, voice = 1, pitch = 118, last = 0
  for (let i = 0; i < n; i++) {
    if (left-- <= 0) { left = RATE * (.09 + .12 * rnd()); goal = [300 + 500 * rnd(), 900 + 1400 * rnd(), 2300 + 700 * rnd()]; voice = rnd() < .75 ? 1 : 0; hush = rnd() < .12 ? 0 : 1; if (rnd() < .2) pitch = 100 + 50 * rnd() }
    f = f.map((v, k) => v + (goal[k] - v) * .0012); amp += ((hush ? .5 + .5 * voice : 0) - amp) * .003
    phase += (pitch + 14 * Math.sin(i / RATE * 5)) / RATE; if (phase > 1) phase--
    let s = voice ? (phase < .4 ? Math.sin(Math.PI * phase / .4) : 0) - .25 + (rnd() - .5) * .06 : (rnd() - .5) * .7; const d = s - last; last = s; s = d * 3 + s * .15
    for (let k = 0; k < 3; k++) { const r = Math.exp(-Math.PI * (70 + 40 * k) / RATE), c = 2 * r * Math.cos(2 * Math.PI * f[k] / RATE), v = s * (1 - r) * 2 + c * st[2 * k] - r * r * st[2 * k + 1]; st[2 * k + 1] = st[2 * k]; st[2 * k] = v; s = k ? s * .25 + v : v }
    y[i] = s * amp
  }
  return y
}
/** Give a sound the long-term spectrum of everyday speech at a chosen level. */
function speechShaped(x, level) {
  const a = analyse(x), size = 2 ** Math.ceil(Math.log2(x.length)), re = new Float64Array(size), im = new Float64Array(size), g = F.map((f, b) => [f, NORMAL[b] - db(a.long[b])]); re.set(x); fft(re, im)
  for (let k = 0; k < size; k++) { const f = Math.min(k, size - k) * RATE / size, v = f < 60 ? 0 : 10 ** ((curve(g, f) + level - NORMAL_LEVEL) / 20); re[k] *= v; im[k] *= v }
  fft(re, im, true); return re.subarray(0, x.length)
}
let programme = null, presenter = null
/** What is on television: a recording at 24 000 samples a second. */
export function tune(x) { programme = x; presenter = null }

/** How much more sound a healthy ear needs at each frequency than at 1000 Hz (ISO 389-7, free field). */
const QUIET = [[125, 19.7], [250, 9], [500, 2], [750, 0], [1500, 0], [2000, -3.7], [3000, -8.2], [4000, -7.8], [6000, 1.9], [8000, 10.2], [10000, 11.5]]
const ERB = f => 24.7 * (4.37e-3 * f + 1), CATCH_UP = 105  // at 105 dB a damaged ear hears as loud as a healthy one

/** How coarse her ear is: wider filters and more smearing for a bigger loss (steps of the Cambridge simulator). */
export function coarseness(hearing) {
  const m = [2000, 3000, 4000, 6000, 8000].reduce((s, f) => s + curve(hearing, f), 0) / 5
  return m > 56 ? { wide: 3, step: 2.25, lower: 4, upper: 2 } : m > 35 ? { wide: 2, step: 1.5, lower: 2.4, upper: 1.6 } : m > 15 ? { wide: 1.5, step: 1.125, lower: 1.6, upper: 1.1 } : { wide: 1.5, step: 1.125 }
}

/** Baer & Moore 1993: replace each short spectrum by the one that wide, blurry ear filters would give. */
const smearing = new Map()
function smearMatrix(lower, upper, n) {
  const key = lower + '/' + upper; if (smearing.has(key)) return smearing.get(key)
  const filters = (rl, ru) => { const m = Array.from({ length: n }, () => new Float64Array(n)); m[0][0] = 2 / (rl + ru)
    for (let i = 1; i < n; i++) { const f = i * RATE / 2 / n, erb = ERB(f); for (let j = 0; j < n; j++) { const g = Math.abs(i - j) / i * 4 * f / (erb * (j < i ? rl : ru)); m[i][j] = (1 + g) * Math.exp(-g) / (erb * (rl + ru) / 49.4) } } return m }
  const A = filters(1, 1), W = filters(lower, upper)          // solve A·S = W: undo the healthy filters, apply the wide ones
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r
    if (p !== c) { [A[p], A[c]] = [A[c], A[p]]; [W[p], W[c]] = [W[c], W[p]] }
    for (let r = c + 1; r < n; r++) { const q = A[r][c] / A[c][c]; if (!q) continue; for (let k = c; k < n; k++) A[r][k] -= q * A[c][k]; for (let k = 0; k < n; k++) W[r][k] -= q * W[c][k] }
  }
  for (let r = n - 1; r >= 0; r--) { for (let q = r + 1; q < n; q++) { const v = A[r][q]; if (v) for (let k = 0; k < n; k++) W[r][k] -= v * W[q][k] } const d = A[r][r]; for (let k = 0; k < n; k++) W[r][k] /= d }
  smearing.set(key, W); return W
}
function smear(x, { lower, upper }) {
  const size = 256, n = size / 2, frame = 192, hop = 48, S = smearMatrix(lower, upper, n), y = new Float64Array(x.length + frame), re = new Float64Array(size), im = new Float64Array(size), mag = new Float64Array(n), w = new Float64Array(frame)
  for (let i = 0; i < frame; i++) w[i] = (.5 - .5 * Math.cos(2 * Math.PI * (i + .5) / frame)) / Math.sqrt(1.5)
  for (let s = 0; s < x.length; s += hop) {
    re.fill(0); im.fill(0); for (let i = 0; i < frame; i++) re[i] = w[i] * (x[s + i] || 0)
    fft(re, im); for (let k = 0; k < n; k++) mag[k] = re[k] * re[k] + im[k] * im[k]
    for (let k = 0; k < n; k++) { let p = 0; const row = S[k]; for (let j = 0; j < n; j++) p += row[j] * mag[j]; const g = mag[k] > 1e-30 ? Math.sqrt(Math.max(0, p) / mag[k]) : 0; re[k] *= g; im[k] *= g; if (k) { re[size - k] = re[k]; im[size - k] = -im[k] } }
    re[n] = im[n] = im[0] = 0; fft(re, im, true); for (let i = 0; i < frame; i++) y[s + i] += re[i] * w[i]
  }
  return y.subarray(0, x.length)
}

/** Pass a sound (in units where 1 = 0 dB SPL) through a damaged cochlea: blur, then faint sounds vanish while loud ones stay loud. */
export function cochlea(x, hearing) {
  const c = coarseness(hearing), src = c.lower ? smear(x, c) : x, n = x.length, out = new Float64Array(n), at = f => 21.4 * Math.log10(4.37e-3 * f + 1), back = e => (10 ** (e / 21.4) - 1) / 4.37e-3
  const env = new Float64Array(n), sig = new Float64Array(n)
  for (let e = at(90); e < at(10500); e += c.step) {
    const f = back(e), wide = c.wide * 1.019 * ERB(f), lam = Math.exp(-2 * Math.PI * wide / RATE), th = 2 * Math.PI * f / RATE, ar = lam * Math.cos(th), ai = lam * Math.sin(th), g = 1 - lam, delay = Math.round(4 * lam / (1 - lam)), pr = Math.cos(th * delay), pi = -Math.sin(th * delay)
    const z = new Float64Array(8), quiet = curve(QUIET, f), top = CATCH_UP + quiet, slope = CATCH_UP / (CATCH_UP - Math.min(90, curve(hearing, f))) - 1, max = 10 ** (top / 20) * Math.SQRT2
    for (let i = 0; i < n + delay; i++) {                      // a fourth-order gammatone filter, as four complex one-pole filters
      let vr = i < n ? src[i] : 0, vi = 0
      for (let k = 0; k < 8; k += 2) { const r = g * vr + ar * z[k] - ai * z[k + 1], q = g * vi + ar * z[k + 1] + ai * z[k]; z[k] = vr = r; z[k + 1] = vi = q }
      if (i >= delay) { sig[i - delay] = 2 * (vr * pr - vi * pi); env[i - delay] = 2 * Math.hypot(vr, vi) }
    }
    const a = 1 - Math.exp(-2 * Math.PI * .75 * Math.min(100, ERB(f)) / RATE); let s = 0
    for (let i = 0; i < n; i++) env[i] = s += (env[i] - s) * a
    s = 0; for (let i = n - 1; i >= 0; i--) env[i] = s += (env[i] - s) * a
    for (let i = 0; i < n; i++) out[i] += sig[i] * (slope ? (Math.min(env[i], max) / max) ** slope : 1)
  }
  const even = c.step / (c.wide * 1.0185 * 1.019 * 1.2)      // the filters overlap; this makes their sum 1 again
  for (let i = 0; i < n; i++) out[i] *= even
  return out
}

/** The whole journey as sound. gain: digital level to dB SPL at 1 m. Returns digital samples on the same scale as x. */
export function listen(x, gain, scene, hearing) {
  const unit = 10 ** (gain / 20); let y = inRoom(x, scene); for (let i = 0; i < y.length; i++) y[i] *= unit
  if (scene.tv) { presenter ||= speechShaped(inRoom(programme || mumble(9), { far: 2.5 }), ROOM.tv); for (let i = 0; i < y.length; i++) y[i] += presenter[(i + 4000) % presenter.length] }
  if (hearing.some(([, l]) => l > 0)) y = cochlea(y, hearing)
  return Float32Array.from(y, v => v / unit)
}
