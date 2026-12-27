// voice.js: reads any Vietnamese sentence aloud, on this device, so that nobody has to record anything.
//
//   spelling → sounds     every syllable is a beginning, a tone and a rhyme; foreign words come from a short list
//   sounds → melody       which word matters, which ones slip by, where does the voice rise
//   melody → waveform     ViVút 1.0 by Toàn Trần (Apache License 2.0), a network with less than a million numbers,
//                         written anew in plain JavaScript: no library, no server
//
// ViVút by itself gives an average, rather flat reading. The lengths, the melody and the loudness of the words are set here.

import { RATE, fft, raised, resample } from './ear.js'

const HOP = 300, FPS = RATE / HOP                        // samples per step, steps per second
let T = null                                                    // the tables of the network, by name
const half = h => { const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * (f / 1024) }

/** Reads voice.bin: a short table of contents, then the numbers in half precision. Returns the rest of the file. */
function open(buffer) {
  const size = new DataView(buffer).getUint32(0, true), text = new TextDecoder(), head = JSON.parse(text.decode(new Uint8Array(buffer, 4, size))), raw = new Uint16Array(buffer, 4 + size, head.numbers), all = Float32Array.from(raw, half)
  T = {}; for (const [name, [at, ...shape]] of Object.entries(head.tables)) T[name] = Object.assign(all.subarray(at, at + shape.reduce((a, b) => a * b, 1)), { shape })
  return { head, rest: text.decode(new Uint8Array(buffer, 4 + size + head.numbers * 2)) }
}

// ───────────────────────────────────────────────────────── the small parts

const silu = v => v / (1 + Math.exp(-v)), sigmoid = v => 1 / (1 + Math.exp(-v)), clip = (v, a, b) => Math.min(b, Math.max(a, v))
/** One layer: every row of x times the table W, plus b. Four sums at a time, which is what a processor likes. */
function dense(x, W, b, f) {
  const [to, from] = W.shape, n = x.length / from, y = new Float32Array(n * to)
  for (let t = 0; t < n; t++) {
    const p = t * from, q = t * to; let c = 0
    for (; c + 3 < to; c += 4) { let s0 = b ? b[c] : 0, s1 = b ? b[c + 1] : 0, s2 = b ? b[c + 2] : 0, s3 = b ? b[c + 3] : 0, w = c * from; for (let i = 0; i < from; i++, w++) { const v = x[p + i]; s0 += v * W[w]; s1 += v * W[w + from]; s2 += v * W[w + 2 * from]; s3 += v * W[w + 3 * from] } y[q + c] = s0; y[q + c + 1] = s1; y[q + c + 2] = s2; y[q + c + 3] = s3 }
    for (; c < to; c++) { let s = b ? b[c] : 0, w = c * from; for (let i = 0; i < from; i++) s += x[p + i] * W[w + i]; y[q + c] = s }
  }
  if (f) for (let i = 0; i < y.length; i++) y[i] = f(y[i]); return y
}
/** Every row to mean 0 and spread 1, then to its own gain and shift. */
function norm(x, gain, shift) {
  const d = gain.length, y = new Float32Array(x.length)
  for (let p = 0; p < x.length; p += d) { let m = 0, v = 0; for (let i = 0; i < d; i++) m += x[p + i]; m /= d; for (let i = 0; i < d; i++) v += (x[p + i] - m) ** 2; const k = 1 / Math.sqrt(v / d + 1e-5); for (let i = 0; i < d; i++) y[p + i] = (x[p + i] - m) * k * gain[i] + shift[i] }
  return y
}
const add = (x, y) => { for (let i = 0; i < x.length; i++) x[i] += y[i]; return x }
const part = (a, i, n) => a.subarray(i * n, (i + 1) * n)

/** A transformer whose four rounds share one set of tables: look around (attention), think (a gated layer). */
function rounds(name, x, past, ahead, gains, shifts, rest) {
  const S = k => T[name + '.' + k], d = S('q').shape[0], n = x.length / d, H = 4, e = d / H, turn = e / 2, freq = S('freq'), cos = new Float32Array(n * turn), sin = new Float32Array(n * turn), tick = rest || (() => {})
  for (let t = 0; t < n; t++) for (let i = 0; i < turn; i++) { cos[t * turn + i] = Math.cos(t * freq[i]); sin[t * turn + i] = Math.sin(t * freq[i]) }
  const spin = q => { for (let t = 0; t < n; t++) for (let h = 0; h < H; h++) { const p = t * d + h * e; for (let i = 0; i < turn; i++) { const a = q[p + i], b = q[p + turn + i], c = cos[t * turn + i], s = sin[t * turn + i]; q[p + i] = a * c - b * s; q[p + turn + i] = b * c + a * s } } return q }
  return (async () => {
    for (let r = 0; r < 4; r++) {
      const h = norm(x, gains(r), shifts(r)), q = spin(dense(h, S('q'), S('q.b'))), k = spin(dense(h, S('k'), S('k.b'))), v = dense(h, S('v'), S('v.b')), o = new Float32Array(n * d), memK = part(S('memK'), r, H * 2 * e), memV = part(S('memV'), r, H * 2 * e), w = new Float32Array(past + ahead + 3)
      for (let g = 0; g < H; g++) for (let t = 0; t < n; t++) {
        const p = t * d + g * e, from = Math.max(0, t - past), to = Math.min(n - 1, t + ahead), m = to - from + 3; let top = -1e9, sum = 0
        for (let j = 0; j < m; j++) { const K = j < 2 ? memK : k, z = j < 2 ? (g * 2 + j) * e : (from + j - 2) * d + g * e; let s = 0; for (let i = 0; i < e; i++) s += q[p + i] * K[z + i]; w[j] = s; if (s > top) top = s }
        for (let j = 0; j < m; j++) sum += w[j] = Math.exp(w[j] - top)
        for (let j = 0; j < m; j++) { const V = j < 2 ? memV : v, z = j < 2 ? (g * 2 + j) * e : (from + j - 2) * d + g * e, a = w[j] / sum; if (a > 1e-7) for (let i = 0; i < e; i++) o[p + i] += a * V[z + i] }
        let dot = 0, len = 0; for (let i = 0; i < e; i++) { dot += o[p + i] * v[p + i]; len += v[p + i] ** 2 } dot /= (Math.sqrt(len) + 1e-6) ** 2; for (let i = 0; i < e; i++) o[p + i] -= dot * v[p + i]      // only what the others say, not what it says itself
      }
      add(x, dense(o, S('out'), part(S('out.b'), r, d))); const u = norm(x, S('gain2'), S('shift2')), gate = dense(u, S('gate'), S('gate.b'), silu), up = dense(u, S('up'), S('up.b')); for (let i = 0; i < up.length; i++) up[i] *= gate[i]
      add(x, dense(up, S('down'), part(S('down.b'), r, d))); await tick()
    }
    return x
  })()
}

// ───────────────────────────────────────────────────────── the stations

/** ids: the sounds of a sentence. who: one of the voices in the file. Returns what the network thinks of every sound, and its length in steps. */
async function lengths(ids, who, tick) {
  const v = T['voice.' + who], d = 96, x = new Float32Array(ids.length * d)
  ids.forEach((id, t) => { for (let i = 0; i < d; i++) x[t * d + i] = T.emb[id * d + i] + v[i] + T['encoder.first'][i] })
  await rounds('encoder', x, 59, 2, () => T['encoder.gain'], () => T['encoder.shift'], tick)
  const h = dense(dense(x, T['length.0'], T['length.0.b'], silu), T['length.1'], T['length.1.b']); return { x, who: v.subarray(d), want: Array.from(h, q => Math.exp(clip(q, 0, 4.5))) }
}
/** long: the length of every sound in whole steps. Returns 88 numbers for every step: height, voiced or not, 48 for the colour, 5 + 33 for the noise. */
async function frames({ x, who }, long, tick) {
  const n = long.length, d = 160, F = long.reduce((a, b) => a + b, 0), a = new Float32Array(n * 97); for (let t = 0; t < n; t++) { a.set(x.subarray(t * 96, t * 96 + 96), t * 97); a[t * 97 + 96] = Math.log(long[t]) }
  const base = add(dense(who, T.who, T['who.b']), T['token.b']), token = dense(a, T.token, base), y = new Float32Array(F * d), W = T.time; let f = 0
  long.forEach((l, t) => { for (let i = 0; i < l; i++, f++) { const u = l > 1 ? i / (l - 1) : .5, k = [u, u * u, Math.min(i, 10), Math.min(l - 1 - i, 10), Math.tanh(f / 300)]; for (let c = 0; c < d; c++) { let s = token[t * d + c]; for (let q = 0; q < 5; q++) s += k[q] * W[q * d + c]; y[f * d + c] = s } } })
  const m = dense(dense(who, T['decoder.film0'], T['decoder.film0.b'], silu), T['decoder.film1'], T['decoder.film1.b']), mix = r => { const g = m.subarray(r * 2 * d, r * 2 * d + d), b = m.subarray(r * 2 * d + d, r * 2 * d + 2 * d); return [part(T['decoder.gain'], r, d).map((v, i) => v * (1 + g[i])), part(T['decoder.shift'], r, d).map((v, i) => v * (1 + g[i]) + b[i])] }, set = [0, 1, 2, 3].map(mix)
  await rounds('decoder', y, 121, 4, r => set[r][0], r => set[r][1], tick)
  const h = dense(y, T.head, T['head.b']), voiced = new Float32Array(F), high = new Float32Array(F)                                      // height in half tones above 181 Hz
  for (let t = 0; t < F; t++) { high[t] = clip(h[t * 88], -1.35, 1) * 12 / Math.LN2; voiced[t] = sigmoid(h[t * 88 + 1]) }
  return { h, high, voiced, who, F }
}
/** From the numbers of frames() to the waveform. high: the height to sing, in half tones above 181 Hz. For a fuller voice than the network's own: firm: how much firmer the pulse, creak and air: how much of the rattle and of the breath under the vowels stays. */
async function render({ h, voiced, who, F }, high, { firm = .4, creak = .3, air = .35 }, tick) {
  // what the vocoder sees of every step: itself, three steps before and one after
  const D = 88, see = new Float32Array((F + 4) * D); for (let t = 0; t < F; t++) { const p = (t + 3) * D; see.set(h.subarray(t * D, t * D + D), p); see[p] = high[t] * Math.LN2 / 12; see[p + 1] = voiced[t]; for (let i = 50; i < 55; i++) see[p + i] = .03 + .97 * sigmoid(see[p + i]) }
  const wide = new Float32Array(F * 5 * D); for (let t = 0; t < F; t++) wide.set(see.subarray(t * D, (t + 5) * D), t * 5 * D)
  let x = norm(dense(wide, T['v.stem'], T['v.stem.b']), T['v.gain0'], T['v.shift0']); const d = 120, m = dense(dense(who, T['v.film0'], T['v.film0.b'], silu), T['v.film1'], T['v.film1.b'])
  for (let r = 0; r < 4; r++) {
    const g = m.subarray(r * 2 * d, r * 2 * d + d), b = m.subarray(r * 2 * d + d, r * 2 * d + 2 * d), K = part(T['v.conv'], r, d * 7), kb = part(T['v.conv.b'], r, d), y = new Float32Array(F * d), far = 2 ** r
    for (let t = 0; t < F; t++) for (let c = 0; c < d; c++) { let s = kb[c]; for (let k = 0; k < 7; k++) { const u = t - (6 - k) * far; if (u >= 0) s += K[c * 7 + k] * x[u * d + c] } y[t * d + c] = s }
    add(x, dense(dense(norm(y, part(T['v.gain'], r, d).map((v, i) => v * (1 + g[i])), part(T['v.shift'], r, d).map((v, i) => v * (1 + g[i]) + b[i])), T['v.a' + r], T[`v.a${r}.b`], silu), T['v.b' + r], T[`v.b${r}.b`])); if (tick) await tick()
  }
  x = norm(x, T['v.gain1'], T['v.shift1'])
  const soft = dense(x, T['v.tilt'], T['v.tilt.b'], sigmoid), look = dense(x, T['v.head'], T['v.head.b'], v => v * .5 * (1 + erf(v / Math.SQRT2))), creaky = dense(look, T['v.creaky'], T['v.creaky.b'], sigmoid)
  // the phase of the vocal folds; between two voiced steps the height glides
  const N = 512, B = 257, step = new Float64Array(F + 2), on = new Uint8Array(F + 2), glide = new Float64Array(F + 1), out = new Float32Array(F * HOP + N); for (let t = -1; t <= F; t++) { const p = (t + 3) * D; step[t + 1] = Math.exp(clip((t < 0 || t === F ? 0 : see[p]) + 5.2, 3.85, 6.2)) * 2 * Math.PI / RATE; on[t + 1] = t >= 0 && t < F && see[p + 1] > .5 } for (let t = 0; t <= F; t++) glide[t] = on[t] && on[t + 1] ? step[t + 1] - step[t] : 0
  const slow = Array.from({ length: N }, (_, n) => n < 150 ? n * n / 600 - n / 2 : -37.5), late = Array.from({ length: N }, (_, n) => n < 150 ? 0 : (n - 150) ** 2 / 600), win = Array.from({ length: N }, (_, n) => { const k = Math.min(n, N - 1 - n); return k < 212 ? Math.sin(Math.PI / 2 * (k + .5) / 212) : 1 })
  const mel = f => Math.log10(1 + f / 700), bent = Array.from({ length: B }, (_, k) => Math.PI * mel(k * RATE / N) / mel(RATE / 2)), wave = Float32Array.from({ length: 48 * B }, (_, i) => Math.cos(Math.floor(i / B) * bent[i % B])), re = new Float64Array(N), im = new Float64Array(N), sum = new Float64Array(B * 6)
  const over = (table, from, k, row, q) => { for (let i = 0; i < k; i++) { const v = from[row + i]; if (v) for (let b = 0, w = i * B; b < B; b++, w++) sum[q * B + b] += v * table[w] } }
  let phase = 0
  for (let t = 0; t < F; t++) {
    const p = (t + 3) * D, w = step[t + 1], v = see[p + 1], open_ = sigmoid(1.5 * (see[p + 2] + 9)), a = .55 + .435 * (soft[t] + firm * (1 - soft[t])), a2 = a * a, H = Math.max(1, Math.floor(10800 / (w * RATE / (2 * Math.PI)))), aH = a ** H, loud = open_ * v / Math.sqrt(.5 * a2 * (1 - aH * aH) / (1 - a2) + 1e-8), base = loud / (2 * a), tail = base * aH, rough = .15 * (creak[t] ?? creak) * creaky[t] * v * open_, C = (t % 32) * N
    // all overtones a, a², a³ … up to 10.8 kHz at once: the sum of a geometric series
    for (let n = 0; n < N; n++) { const q = phase + w * n + glide[t] * slow[n] + glide[t + 1] * late[n]; re[n] = ((tail * a2 * Math.cos(H * q) - tail * a * Math.cos((H + 1) * q) + .5 * base * (1 - a2)) / ((1 + a2) / (2 * a) - Math.cos(q)) - .5 * loud) * win[n] + rough * T['v.creak'][C + n]; im[n] = 0 }
    phase = (phase + w * HOP + 37.5 * (glide[t + 1] - glide[t])) % (2 * Math.PI); fft(re, im); sum.fill(0)
    over(wave, see, 48, p + 2, 0); over(T['v.turn'], see, 48, p + 2, 1); over(T['v.re'], look, 48, t * 48, 2); over(T['v.im'], look, 48, t * 48, 3); over(T['v.hiss'], look, 48, t * 48, 4); const breath = [(1 - v) * open_]; for (let i = 0; i < 5; i++) breath.push(air * v * see[p + 50 + i] * open_); over(T['v.bands'], breath, 6, 0, 5)
    for (let b = 0; b < B; b++) {
      const cr = sum[2 * B + b] + T['v.re'][48 * B + b], ci = sum[3 * B + b] + T['v.im'][48 * B + b], c = Math.cos(sum[B + b]), s = Math.sin(sum[B + b]), fr = cr * c - ci * s, fi = cr * s + ci * c, hiss = Math.exp(clip(sum[4 * B + b] + T['v.hiss'][48 * B + b], -4, 3)) * sum[5 * B + b], g = Math.exp(clip(sum[b], -12, 6)), m64 = (t % 64) * B + b, xr = re[b], xi = im[b]
      re[b] = (xr * fr - xi * fi + hiss * T['v.noiseRe'][m64]) * g; im[b] = (xr * fi + xi * fr + hiss * T['v.noiseIm'][m64]) * g; if (b && b < 256) { re[N - b] = re[b]; im[N - b] = -im[b] }
    }
    im[0] = im[256] = 0; fft(re, im, true); for (let n = 0; n < N; n++) out[t * HOP + n] += re[n] * win[n]; if (tick && t % 60 === 59) await tick()
  }
  return out.subarray(0, F * HOP).map(v => clip(v, -.99, .99))
}
/** The error function (Abramowitz and Stegun 7.1.26). */
function erf(x) { const t = 1 / (1 + .3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y }

// ───────────────────────────────────────────────────────── from spelling to sounds

const LIST = s => s.trim().split(/\s+/), pairs = s => Object.fromEntries(LIST(s).map(p => p.split('=')))
const ID = {}; LIST('7:<ngang> 8:<huyen> 26:<sac> 27:<hoi> 28:<nga> 29:<nang> 30:<sac_nhap> 32:<nang_nhap> 24:A 25:I 31:O 34:ɗ 36:T 37:t̪ 38:aː 39:W 40:əː 41:Y 42:ᵊ 43:a 44:b 46:d 47:e 48:f 49:ĕ 50:h 51:i 52:j 53:k 54:l 55:m 56:n 57:o 58:p 61:s 62:t 63:u 64:v 65:w 66:x 67:y 68:z 69:ɑ 70:ɐ 72:æ 73:iə 74:iɛ 76:ɔ 79:uə 81:ð 82:ʤ 83:ə 84:yə 86:ɛ 87:ɜ 88:-p 89:-t 91:-c 92:ɡ 93:-k 94:-m 95:-n 96:-ŋ 97:-ɲ 98:-w 100:-j 102:ɪ 112:ŋ 114:ɲ 119:θ 123:ɹ 131:ʃ 133:ʧ 135:ʊ 138:ʌ 139:ɣ 147:ʒ 156:ˈ 157:ˌ 177:ᵻ').forEach(s => { const [n, c] = s.split(':'); ID[c] = +n })

// Vietnamese is spelled the way it sounds. A syllable is a beginning, one of six tones, and a rhyme.
const BEGIN = pairs('ngh=ŋ ng=ŋ nh=ɲ th=t tr=ʧ ch=ʧ kh=x ph=f gh=ɣ gi=z qu=k,w b=b c=k d=z đ=ɗ g=ɣ h=h k=k l=l m=m n=n p=p r=ɹ s=s t=t̪ v=v x=s')
const CORE = pairs('a=aː ă=a â=ə e=ɛ ê=e i=i y=i o=ɔ ô=o ơ=əː u=u ư=y ia=iə ya=iə oo=ɔ iê=iɛ yê=iɛ ua=uə uô=uə ưa=yə ươ=yə')
const TAIL = pairs('c=-c ch=-c m=-m n=-n ng=-ŋ nh=-ɲ p=-p t=-t i=-j y=-j o=-w u=-w')
const TONE = { '\u0300': '<huyen>', '\u0301': '<sac>', '\u0303': '<nga>', '\u0309': '<hoi>', '\u0323': '<nang>' }
/** "thuốc" → [t, <sac_nhap>, uə, -c]; null when it is no Vietnamese syllable. */
export function syllable(word) {
  const parts = word.toLowerCase().normalize('NFD'), marks = [...parts].filter(c => TONE[c]), w = parts.replace(/[\u0300\u0301\u0303\u0309\u0323]/g, '').normalize('NFC')
  if (marks.length > 1 || !/^[a-zăâđêôơư]+$/.test(w)) return null
  let on = [3, 2, 1].map(n => w.slice(0, n)).find(b => BEGIN[b]) || '', r = w.slice(on.length); if (on === 'gi' && (!r || /^[^aăâeêioôơuư]/.test(r) || /^ê[nmcpt]|^êng|^êu/.test(r))) { on = 'g i'; r = 'i' + r }      // gì, gìn, giếng: the i is also the vowel
  if (on === 'qu' && r[0] === 'ô') { on = 'c'; r = 'u' + r }                    // quốc is said "cuốc"
  const m = r.match(/^(o(?=[aăe])|u(?=[âêơy]))?(iê|yê|uô|ươ|ia|ya|ua|ưa|oo|[aăâeêioôơuưy])(ch|ng|nh|[cmnptiyou])?$/); if (!m) return null
  const [, glide, core, tail = ''] = m; if (on === 'qu' && glide || core === 'ya' && !glide || core === 'y' && tail && !glide && on !== 'qu') return null
  let v = CORE[core], t = tail && TAIL[tail]; if (tail && !t) return null
  if (/^(ch|nh)$/.test(tail)) { if (core === 'a') v = 'ĕ'; else if (!/^[iêy]$/.test(core)) return null }
  if ((tail === 'c') && /^[oô]$/.test(core)) t = '-k'
  if (/^(ay|au)$/.test(core + tail)) v = 'a'; if (core + tail === 'ưu') v = 'i'
  const shut = /^(c|ch|p|t)$/.test(tail), tone = TONE[marks[0]] || '<ngang>'; if (shut && !/sac|nang/.test(tone)) return null
  return [...(on === 'g i' ? ['z'] : on ? BEGIN[on].split(',') : []), ...(glide ? ['w'] : []), shut ? tone.replace('>', '_nhap>') : tone, v, ...(t ? [t] : [])]
}

// Foreign words: the everyday ones the way a Vietnamese family says them, the rest from a list of 5 000 English words in voice.bin, everything else by rules.
const HOME = pairs(`tv=ti_vi tivi=ti_vi ok=ô_kê oke=ô_kê okay=ô_kê wifi=oai_phai zalo=da_lô facebook=phây_búc fb=phây_búc youtube=diu_túp tiktok=tích_tóc google=gu_gồ gmail=gi_meo email=i_meo mail=meo messenger=mét_sen_giơ internet=in_tơ_nét
 online=on_lai offline=óp_lai laptop=láp_tóp iphone=ai_phôn ipad=ai_pát smartphone=sờ_mát_phôn video=vi_đê_ô camera=ca_mê_ra radio=ra_đi_ô photo=phô_tô selfie=seo_phi clip=cờ_líp livestream=lai_sờ_trim game=ghêm chat=chát robot=rô_bốt karaoke=ca_ra_ô_kê
 taxi=tắc_xi bus=buýt grab=gờ_ráp shopee=sốp_pi lazada=la_da_đa shop=sốp ship=síp shipper=síp_pơ sale=seo menu=me_nu pizza=pi_da hamburger=ham_bơ_gơ burger=bơ_gơ sandwich=xăng_uých salad=sa_lát cafe=cà_phê cà-phê=cà_phê socola=sô_cô_la coca=cô_ca pepsi=pép_si yaourt=da_ua xiro=xi_rô
 noel=nô_en bye=bai hello=hê_lô hi=hai sorry=so_ri mv=em_vi fan=phan idol=ai_đồ show=sâu tour=tua toilet=toa_lét gas=ga gara=ga_ra stress=sờ_trét tablet=táp_lét bluetooth=bờ_lu_tút loa=loa remote=ri_mốt pin=pin
 atm=a_tê_em usb=u_ét_bê vtv=vê_tê_vê htv=hát_tê_vê bhyt=bảo_hiểm_y_tế kg=ki_lô km=ki_lô_mét cm=xăng_ti_mét mm=mi_li_mét`)
const SHORT = Object.fromEntries([...'ɑæʌɔWIɛAɪiOYʊuəɐᵊᵻɜbʧdðfɡhʤklmnŋpɹsʃtθvwjzʒTˈˌ'].map((c, i) => ["aqxoWIeAyiOYUu@6=:3bCdDfghJklmnNprsStTvwjzZ%',"[i], c]))
let words = new Map
/** The list is sorted; every line starts with the number of letters it shares with the line before. */
function learn(list) { let last = ''; words = new Map; for (const l of list.split('\n')) { const [a, b] = l.split(' '), w = last.slice(0, +a[0]) + a.slice(1); words.set(last = w, b) } }
// a letter group, what may stand before it, what may come after it, how it sounds; the first line that fits counts. V = a vowel, C = a consonant, ^ = the edge of the word, + = one of e i y
const RULE = `augh..=ɔ aigh..=A eigh..=A igh..=I ough..t=ɔ ough..=O tch..=ʧ dge..=ʤ tion..=ʃən ssion..=ʃən sion.V.=ʒən sion..=ʃən cian..=ʃən cious..=ʃəs tious..=ʃəs ture..^=ʧəɹ sure.V.^=ʒəɹ sch..=ʃ
 ch..=ʧ sh..=ʃ th..=θ ph..=f gh..^=ɡ gh..= nh..=n wh..=w ck..=k ng..^=ŋ nk..=ŋk qu..=kw kn.^.=n wr.^.=ɹ gn.^.=n ps.^.=s mb..^=m sc..+=s ss..=s ll..=l mm..=m nn..=n pp..=p bb..=b dd..=d ff..=f tt..=t gg..=ɡ cc..+=ks cc..=k rr..=ɹ zz..=z
 air..=ɛɹ are..^=ɛɹ ear..C=ɜɹ ear..=ɪɹ eer..=ɪɹ ere..^=ɪɹ ier..^=iəɹ ire..^=Iəɹ oar..=ɔɹ oor..=ɔɹ ore..^=ɔɹ our..=Wəɹ ure..^=jʊɹ ar..=ɑɹ er..^=əɹ er..=ɜɹ ir..=ɜɹ or.C.^=əɹ or..=ɔɹ ur..=ɜɹ
 ai..=A ay..=A au..=ɔ aw..=ɔ ea..=i ee..=i ei..=i ey..^=i ey..=A eu..=u ew..=u ie..^=I ie..=i oa..=O oe..^=O oi..=Y oy..=Y oo..k=ʊ oo..=u ou..=W ow..^=O ow..=W ue..^=u ui..=u
 a..Ce=A a..C+=A a..^=ə a..=æ e.C.^= e..Ce=i e..^=i e..=ɛ i..Ce=I i..V=i i..nd=I i..^=i i..=ɪ o..Ce=O o..^=O o..V=O o..=ɑ u..Ce=u u..^=u u..=ʌ y.^.V=j y.C.^=i y..=ɪ
 c..+=s c..=k g..+=ʤ g..=ɡ j..=ʤ s.V.^=z s.V.V=z s..=s x.^.=z x..=ks b..=b d..=d f..=f h..=h k..=k l..=l m..=m n..=n p..=p q..=k r..=ɹ t..=t v..=v w..=w z..=z '..=`.trim().split(/\s+/).map(r => { const [l, s] = r.split('='), [g, a, z] = l.split('.'); return [g, a, z, s] })
const fits = (rest, z) => !z || (z === '^' ? !rest : z.length > 1 ? (z[0] === 'C' ? /^[^aeiouy]/.test(rest) && rest[1] === z[1] && rest.length === 2 : rest.startsWith(z)) || z === 'C+' && /^[^aeiouy][eiy]$/.test(rest) : z === 'V' ? /^[aeiouy]/.test(rest) : z === 'C' ? /^[^aeiouy]/.test(rest) : z === '+' ? /^[eiy]/.test(rest) : rest.startsWith(z))
function guess(w) {
  const out = []; let i = 0
  while (i < w.length) { const r = RULE.find(([g, a, z]) => w.startsWith(g, i) && (!a || (a === '^' ? !i : a === 'V' ? /[aeiouy]/.test(w[i - 1] || '') : /[^aeiouy]/.test(w[i - 1] || ''))) && fits(w.slice(i + g.length), z)); if (r) { out.push(r[3]); i += r[0].length } else i++ }
  const s = out.join(''), vowels = [...s.matchAll(/[ɑæʌɔWIɛAɪiOYʊuəɜ]/g)]; if (!vowels.length) return s
  const k = vowels.findIndex(v => v[0] !== 'ə'), late = /(tion|sion|cian|ic|ious|ity)$/.test(w) ? Math.max(0, vowels.length - (/ity$/.test(w) ? 3 : 2)) : /^(a|be|de|re|en|pre)[^aeiou]+[aeiou]+[^aeiou]/.test(w) && vowels.length === 2 ? 1 : Math.max(0, k), at = vowels[late].index; return s.slice(0, at) + 'ˈ' + s.slice(at)
}
const LETTER = 'ây bi xi đi i ép di ếch ai giây cây eo em en âu pi kiu a ét ti diu vi vê_kép ích oai dét'.split(' ')
/** "teacher's" → tˈiʧəɹz */
function english(word) {
  const w = word.toLowerCase().replace(/’/g, "'"), get = q => words.has(q) ? [...words.get(q)].map(c => SHORT[c]).join('') : null, whole = get(w); if (whole) return whole
  const s = q => q + (/[pktfθ]$/.test(q) ? 's' : /[szʃʒʧʤ]$/.test(q) ? 'ᵻz' : 'z'), ed = q => q + (/[tdT]$/.test(q) ? 'ᵻd' : /[pkfθsʃʧ]$/.test(q) ? 't' : 'd'); let m, q
  if ((m = w.match(/^(.+)'s?$/)) && (q = english(m[1]))) return s(q)
  if ((m = w.match(/^(.+[^s])s$/)) && (q = get(m[1]) || /es$/.test(w) && (get(w.slice(0, -2)) || /ies$/.test(w) && get(w.slice(0, -3) + 'y')))) return s(q)
  if ((m = w.match(/^(.+)ed$/)) && (q = get(m[1]) || get(m[1] + 'e') || get(m[1].slice(0, -1)))) return ed(q)
  if ((m = w.match(/^(.+)ing$/)) && (q = get(m[1]) || get(m[1] + 'e') || /(.)\1$/.test(m[1]) && get(m[1].slice(0, -1)))) return q + 'ɪŋ'
  if ((m = w.match(/^(.+)(ly|ness|ful|less|er|y|ish)$/)) && (q = get(m[1]) || /^(er|y)$/.test(m[2]) && get(m[1] + 'e'))) return q + { ly: 'li', ness: 'nəs', ful: 'fᵊl', less: 'ləs', er: 'əɹ', y: 'i', ish: 'ɪʃ' }[m[2]]
  if ((m = w.match(/^(un|re|super|over|under|out|non|anti)(.{3,})$/)) && (q = get(m[2]))) { const p = { re: 'ɹi', un: 'ʌn', non: 'nɑn', anti: 'ænti' }[m[1]] || get(m[1])?.replace(/[ˈˌ]/g, ''); if (p) return p + q }
  for (let i = w.length - 3; i > 2; i--) { const a = get(w.slice(0, i)), b = get(w.slice(i)); if (a && b && /[ˈ]/.test(a + b)) return a + b.replace(/ˈ/g, 'ˌ') }                    // two words in one
  return guess(w.normalize('NFD').replace(/[^a-z']/g, ''))
}
const spelled = w => /^[A-ZĐ]{2,5}$/.test(w) && !words.has(w.toLowerCase()) || /^[^aeiouyàáâãèéêìíòóôõùúăđĩũơưạ-ỹ']+$/i.test(w)
/** The sounds of one word, syllable by syllable, as numbers of the network. vi: false when it is read as an English word. */
function sounds(word) {
  const code = l => l.map(s => ID[s]), home = l => ({ vi: true, parts: l.map(q => syllable(q)).filter(Boolean).map(code) }), w = word.toLowerCase(), s = syllable(word)
  if (HOME[w]) return home(HOME[w].split('_')); if (s && !/^[A-ZĐ]{2,5}$/.test(word) || s && /[^A-Z]/.test(word)) return { vi: true, parts: [code(s)] }
  if (spelled(word)) { const l = home([...w].flatMap(c => c === 'đ' ? ['đê'] : (LETTER[c.charCodeAt(0) - 97] || '').split('_'))); if (l.parts.length) return l }
  return s ? { vi: true, parts: [code(s)] } : { vi: false, parts: [code([...english(word)])] }
}

const set = s => new Set(s.trim().split(/\s+/)), low = s => s.toLowerCase()
const KIND = {
  light: set('của ở với thì là mà và để cho từ đã đang sẽ bị được những các cái con lúc cũng như nên vì nếu khi bằng rằng do tại cùng hay hoặc'),
  who: set('tôi tớ mình bà ông cháu con em anh chị mẹ bố ba má cô chú bác dì cậu mợ nó họ bạn ta chúng tui cụ thằng nội ngoại'), slight: set('đi có về ra vào lên xuống tới đến biết thấy phải xem'),
  tail: set('nhé nha nhá ạ à hả hở nhỉ đấy đó đây kìa kia này nào đi thôi rồi với luôn cơ mà chứ đâu vậy thế ấy á nè không chưa ơi xong nữa nghen'),
  wh: set('ai gì đâu nào sao mấy'), number: set('một hai ba bốn năm sáu bảy tám chín mười mươi mốt lăm trăm nghìn triệu rưỡi nửa'), strong: set('rất quá lắm nhất đừng nhớ phải hết ngay cực siêu chẳng'),
  when: /^((hôm|sáng|trưa|chiều|tối|đêm|ngày|tuần|tháng|năm|cuối|lát|tí|bây|thứ|chủ) (nay|qua|mai|kia|sau|trước|này|tuần|nữa|giờ|hai|ba|tư|năm|sáu|bảy|nhật)|mai|nay)( |$)/,
}
// how a stressed syllable moves, in half tones around the usual height of the voice, for every tone
const curve = s => Object.fromEntries(s.trim().split(/\s*\|\s*/).map(l => { const [k, v] = l.split(':'); return [k, v.trim().split(/\s+/).map(Number)] }))
const SING = {
  main: curve('ngang: 6 8.2 7.2 5 | huyen: 3.8 .8 -4 | sac: 2.5 4.5 9.5 9.5 | sac_nhap: 3.5 7 10.5 10.5 | hoi: 4 0 -3.5 -1 | nga: 4 2.5 7.5 10.5 | nang: 4 3 -1.5 -5 | nang_nhap: 4 2.5 -2 -5'),
  last: curve('ngang: 6 7.5 5.5 2.5 | huyen: 3 -.5 -4.5 -7.5 | sac: 2.5 4.5 9 9.5 | sac_nhap: 3.5 7 10.5 10.5 | hoi: 4 -1 -5 -4 | nga: 3.5 2 7 10 | nang: 3 1.5 -3 -7 | nang_nhap: 3.5 1.5 -3 -6.5'),
  end: curve('ngang: 2 1.6 0 | huyen: .8 -3 -7.5 | sac: -1.5 -1.5 2 7.5 | sac_nhap: 1.5 4.5 8 | hoi: 1 -3 -6 -4.5 | nga: 1.5 0 3.5 6.5 | nang: 1 -1.5 -6.5 | nang_nhap: 1 -2 -6'),
  ask: curve('ngang: 6.5 7 10 | huyen: 3 0 -1.5 | sac: 3 4.5 8 11 | sac_nhap: 4 7.5 11 11 | hoi: 4.5 0 -2.5 .5 | nga: 4 3 8 11 | nang: 4 2 -2 -4 | nang_nhap: 4 2 -2 -4'),
  after: curve('ngang: -1 -2 -3 | huyen: -3.5 -5.5 -8.5 | sac: -2 -1 2 | sac_nhap: -1 1 3 | hoi: -2 -5 -6 | nga: -2 -2 1 | nang: -2 -4 -8 | nang_nhap: -2 -4 -7'),
  call: curve('ngang: 5 8.5 8 3 | huyen: 5.5 2 -2.5 -7 | sac: 2 3.2 7 11 | sac_nhap: 3.5 7 10.5 10.5 | hoi: 4 0 -2 1 | nga: 4 3 8 11 | nang: 4 2 -3 -7 | nang_nhap: 4 2 -3 -6'),
}
//          length in ms, lift in half tones, loudness in dB
const ROLE = { main: [305, 4.5, 0], last: [345, 5, -.3], semi: [262, 3.2, -.8], end: [350, 1, -2], ask: [385, 4.5, -1], call: [415, 5.5, -.3], peak: [225, 2.2, -1.3], mid: [213, .8, -2.3], after: [270, -3, -2.8], who: [175, 0, -3.3], light: [154, -.6, -4] }
const STAY = { ngang: [.6, 0], huyen: [1, -2], sac: [1.05, 1.6], sac_nhap: [1.05, 1], hoi: [1.05, 0], nga: [1.05, 0], nang: [1.05, -1.5], nang_nhap: [1.05, -1.5] }      // unstressed words: how much of the network's own melody, and a slope that keeps the tone clear
const TIME = { nang: .82, sac_nhap: .84, nang_nhap: .78 }, SMALL = { hoi: 1.12, nga: 1.12, nang: .92 }

/** The words of a text in sentences; every word knows its sounds and what comes after it. */
function split(text) {
  const all = [[]]
  for (const token of text.normalize('NFC').split(/\s+/)) {
    const m = token.match(/^[^\p{L}]*(.*?)([^\p{L}]*)$/u), last = all[all.length - 1].at(-1); if (!m[1]) { if (last && /[,;:–—-]/.test(token)) last.rest ||= ','; continue }
    const bits = HOME[low(m[1])] ? [m[1]] : m[1].split(/[-–—/.&+_]+/).filter(Boolean)
    bits.forEach((b, i) => { const s = sounds(b); if (s.parts.some(p => p.length)) all[all.length - 1].push({ text: low(b), ...s, caps: b.length > 1 && b === b.toUpperCase() && b !== low(b), rest: i < bits.length - 1 ? '' : /[.!?…]/.test(m[2]) ? m[2].match(/[!?]/)?.[0] || '.' : /[,;:–—)]/.test(m[2]) ? ',' : '' }) })
    if (/[.!?]/.test(all[all.length - 1].at(-1)?.rest)) all.push([])
  }
  return all.filter(s => s.length)
}

/** Which word carries the sentence, which ones slip by, where does the voice rise. */
function weigh(s, mark) {
  const K = KIND; let from = 0
  s.forEach((w, i) => { if (w.rest || i === s.length - 1) { phrase(s.slice(from, i + 1), i === s.length - 1 ? mark : ','); from = i + 1 } })
  function phrase(p, end) {
    const n = p.length, words = p.map(w => w.text), is = (i, k) => K[k].has(words[i]), all = words.join(' ')
    p.forEach((w, i) => { w.role = is(i, 'light') ? 'light' : is(i, 'who') || is(i, 'slight') ? 'who' : 'mid' }); if (n > 1 && p[0].role !== 'mid') p[0].role = p[0].role === 'who' ? 'mid' : p[0].role
    // a call: "bà ơi", "mẹ ơi"
    const call = words.lastIndexOf('ơi'); if (call >= 0) { p[call].role = 'call'; if (call) p[call - 1].role = 'mid'; if (call < n - 1) p[call].rest ||= ',' }
    const start = call < 0 ? 0 : call + 1; if (start >= n) return
    // when: "chiều nay …"
    const when = words.slice(start).join(' ').match(K.when), w0 = when ? start + when[1].split(' ').length - 1 : -1; if (when && w0 < n - 1) { p[w0].role = 'semi'; if (n - w0 > 3) p[w0].breath = true }
    let e = n - 1; while (e > start && (is(e, 'tail') && !(words[e] === 'kia' && words[e - 1] === 'hôm') || is(e, 'who') && is(e - 1, 'tail'))) e--                                             // the last word before the small words at the end
    const asks = end === '?', closed = asks && words.findLastIndex((w, i) => i > e && /^(không|chưa|à|hả|nhỉ|nhé|chứ)$/.test(w)) >= 0, wh = closed ? -1 : words.findIndex((w, i) => i >= start && K.wh.has(w) && !(w === 'đâu' && !asks)), pick = f => { for (let i = e; i >= start; i--) if (i !== w0 && f(i)) return i; return -1 }
    let main = asks && wh >= 0 ? wh : pick(i => is(i, 'number') && !is(i + 1, 'number') && words[i] !== 'một'); if (main < 0) main = pick(i => is(i, 'strong') && i < e || !is(i, 'light') && !is(i, 'who') && !is(i, 'slight') && !is(i, 'tail')); if (main < 0) main = pick(i => !is(i, 'light') && !is(i, 'who') && !is(i, 'tail')); if (main < 0) main = pick(i => !is(i, 'light')); if (main < 0) main = e
    const tail = n - 1 > main; p[main].role = tail ? 'main' : 'last'; if (asks && wh === n - 1) p[main].role = 'ask'
    // long sentences need a second, smaller peak
    if (main - Math.max(start, w0) > 4) { const k = [3, 2, 4].map(d => main - d).find(i => i > w0 + 1 && p[i].role === 'mid'); if (k) p[k].role = 'peak' }
    if (main - start > 3 && w0 < 0 && p[start].role === 'mid' && /light|who/.test(p[start + 1].role)) p[start].role = 'semi'; words.forEach((w, i) => { if (/^(ai|gì)$/.test(w) && !asks && i < main) p[i].role = 'semi' })
    if (tail) {
      // the small words at the end: one of them carries the melody, what follows it is only added on
      let z = n - 1; const polite = i => words[i] === 'ạ' || is(i, 'who') || words[i] === 'cả' || words[i] === 'nhà'; while (z > main + 1 && polite(z) && is(z - 1, 'tail')) { p[z].role = 'after'; z-- }
      const last = words[z], soft = /^(nhé|nha|nhá|nghen|đây|kìa|nè|nào)$/.test(last); p[z].role = asks && wh < 0 && closed ? 'ask' : soft && !asks ? 'call' : 'end'; if (z < n - 1 && p[z].role === 'end') p[z].role = 'mid'
      if (last === 'ạ' || last === 'nữa') p[z].role = 'end'
    }
    for (const w of p) if (w.caps && !w.name) w.role = w === p[n - 1] ? 'last' : 'main'
  }
}

// ───────────────────────────────────────────────────────── the reading

const soft = (x, s) => { const r = Math.ceil(s * 3.5), k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * s * s))), q = k.reduce((a, b) => a + b); return x.map((_, t) => k.reduce((a, w, i) => a + w * x[Math.min(x.length - 1, Math.max(0, t + i - r))], 0) / q) }
const bend = (z, u) => { const p = u * (z.length - 1), i = Math.min(z.length - 2, Math.floor(p)); return z[i] + (z[i + 1] - z[i]) * (p - i) }
const knee = (v, a, b, q = .5) => v > b ? b + (v - b) * q : v < a ? a + (v - a) * .5 : v
const NAME = Object.fromEntries(Object.entries(ID).map(([k, v]) => [v, k])), VOWEL = /^[aeiouyɐəɛɔɤɯɨʌɑæɪʊɜᵊᵻAIOWYĕ-]/
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
/** How the girl says her consonants: how much voice is in them, then dB more or less at 300, 1000, 2000, 3000, 4000, 5200, 7000 and 9500 Hz. Measured against recordings of women from northern Vietnam: by herself the network says CH and TR like TS, swallows V, and hums N, NH, NG and M too softly. */
const SAY = Object.fromEntries(`v .95 8 8 8 6 2 0 0 0|z .5 3 1 1 4 7 9 2 -4|ɹ .5 3 1 1 4 7 9 2 -4|ɣ .9 0 2 3 3 0 0 0 0|h .6 2 0 0 0 0 0 0 0|b 0 3 1 2 2 0 0 0 0|ɗ 0 5 0 0 0 0 0 0 0|l 0 0 4 7 7 3 3 3 3|m 0 0 2 4 4 0 0 0 0|n 0 0 2 3 3 0 0 0 0|ɲ 0 0 1 2 2 0 0 0 0
|ʧ 0 0 1 1 12 8 1 -4 -7|s 0 0 0 0 4 8 12 3 -5|x 0 0 0 0 5 4 4 2 0|t̪ 0 0 0 0 2 4 5 5 3|-n 0 0 5 7 7 5 3 0 0|-ɲ 0 0 6 8 8 6 3 0 0|-ŋ 0 0 5 6 6 4 0 0 0|-m 0 0 5 6 6 4 0 0 0`.split('|').map(l => { const [c, ...v] = l.trim().split(' '); return [c, v.map(Number)] }))
/** The two speakers: their name in the file, the size of the head (1.06 = 6 % smaller, so a younger voice), how many half tones higher, where the zero of the melody lies, how much of the breath (air) and of the rattle (creak) stays, and a gentle correction of the timbre.
 *  What sounds lively in a low voice sounds like howling in a high one. So the girl rises less (calm, and even less in soft), is pressed down above top, holds the stressed words for a shorter time (hold), keeps the level tone level, lets calls and questions fade, and raises her voice by fewer half tones when she speaks up (shout).
 *  And her tones have to be right: 65 % of her melody (own) and 80 % of her timing (pace, a little faster: tempo) are the network's, which has learned them from people; the low and the broken tones keep their rattle; and in slow speech she takes a breath as at a comma. */
const CAST = {
  girl: { who: 'mai-anh', size: 1, up: 1.5, zero: 2.45, air: .2, creak: .2, rattle: 1, calm: .55, soft: { ask: .36, call: .38, end: .55 }, top: 5, press: .35, hold: { call: .66, ask: .68, last: .85, end: .8, main: .92 }, level: .5, fade: 5, shout: 1.5, own: .65, pace: .8, tempo: 1.02, breath: 1, say: SAY, tone: [.3188, -.1636, -.2449, .0367, -.0673, -.0624, .0339, .0208, .035, .0226, .0216, .0067, .0001, -.0031, -.0051, -.0094] },
  boy: { who: 'duc-tri', size: 1.06, up: 3.2, zero: -10.11, tone: [-.0745, .2169, -.3365, -.1291, -.0727, -.1159, -.083, -.0571, -.014, .0093, .0079, .0122, .0089, .0155, .0125, .0223] },
}
/** A curve in dB at eight heights, written the way the network describes a sound: as cosines along the mel scale. */
const AT = [300, 1000, 2000, 3000, 4000, 5200, 7000, 9500], mel = f => Math.log10(1 + f / 700)
const BANK = AT.map((_, b) => Array.from({ length: 24 }, (_, m) => { let q = 0; for (let k = 0; k < 240; k++) { const u = (k + .5) / 240, p = u * mel(RATE / 2), i = AT.findIndex(f => mel(f) >= p), j = i < 0 ? 7 : i, x = i < 1 ? 1 : (p - mel(AT[j - 1])) / (mel(AT[j]) - mel(AT[j - 1])); q += (j === b ? (i < 1 ? 1 : x) : j - 1 === b && i > 0 ? 1 - x : 0) * Math.cos(m * Math.PI * u) } return q / 240 * (m ? 2 : 1) * Math.LN10 / 20 }))
let ready = null
/** Reads a text aloud. style: 'normal', 'loud' or 'clear'. who: 'girl' or 'boy'. get: loads a file; tick: called now and then, so that the page can breathe. Gives back the waveform at 24 kHz. */
export async function read(text, style = 'normal', { get, tick, who = 'girl' } = {}) {
  await (ready ||= get('voice.bin').then(b => learn(open(b).rest)).catch(e => { ready = null; throw e })); const parts = []
  for (const s of split(text)) parts.push(await sentence(s, style, tick, CAST[who]), new Float32Array(RATE * (style === 'clear' ? .5 : .3)))
  parts.pop(); if (!parts.length) throw new Error('nothing to read'); const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0)); let o = 0; for (const p of parts) { out.set(p, o); o += p.length } return style === 'loud' ? raised(out) : out
}
async function sentence(s, style, tick, cast) {
  const mark = /[.!?]/.test(s.at(-1).rest) ? s.at(-1).rest : '.'; weigh(s, mark); const slow = style === 'clear', ids = [0]
  s.forEach((w, i) => { w.a = ids.length; w.parts.forEach((p, k) => { if (k) ids.push(16); ids.push(...p) }); w.b = ids.length; if (i < s.length - 1) ids.push(w.rest === ',' || cast.breath && slow && !/light|who/.test(w.role) ? 3 : 16) }); ids.push({ '.': 4, '!': 5, '?': 6 }[mark], 0)
  const L = await lengths(ids, cast.who, tick), want = L.want.slice(), sound = ids.map(i => NAME[i] || ' '), vowel = sound.map(c => VOWEL.test(c)), silent = sound.map(c => c[0] === '<' || c === 'ˈ' || c === 'ˌ'), size = cast.size
  want[0] = 3
  for (const [i, w] of s.entries()) {
    const own = want.slice(w.a, w.b).reduce((a, b) => a + b, 0) / FPS * 1000 / w.parts.length; let [ms] = ROLE[w.role]; ms *= cast.hold?.[w.role] || 1
    if (w.vi) { w.tone = sound.slice(w.a, w.b).find(c => c[0] === '<').slice(1, -1); ms *= (ms > 200 ? TIME : SMALL)[w.tone] || 1; ms = ms * (own / 250) ** .5 * (w.parts.length > 1 ? w.parts.length * .85 : 1) }
    else ms = own * w.parts.length * ({ main: 1.1, last: 1.06, semi: 1.03, end: .98, mid: .94, light: .86 }[w.role] || 1)
    if (w.vi && cast.pace) ms = ms ** (1 - cast.pace) * (own * w.parts.length / cast.tempo) ** cast.pace
    if (slow) ms *= { main: 1.35, semi: 1.35, mid: 1.3, who: 1.3, light: 1.3 }[w.role] || 1.25
    let total = ms / 1000 * FPS, hard = 0, easy = 0; const r = total / (own * w.parts.length / 1000 * FPS)
    for (let k = w.a; k < w.b; k++) if (silent[k] || ids[k] === 16) { want[k] = 1; hard++ } else if (!vowel[k]) { want[k] = Math.max(2, want[k] * clamp(r, .65, slow ? 1.6 : 1.35)); if (sound[k] === 'ɗ') want[k] = Math.max(cast.say ? 5 : 7, want[k]); hard += want[k] } else easy += want[k]
    const f = Math.max(.3, (total - hard) / Math.max(1, easy)); for (let k = w.a; k < w.b; k++) if (vowel[k] && !silent[k]) want[k] = Math.max(1.5, want[k] * f)
    if (i < s.length - 1) want[w.b] = Math.max(1, (w.rest === ',' ? (w.role === 'call' ? .12 : .14) : w.breath ? .07 : slow && !/light|who/.test(w.role) ? .09 : 0) * (slow ? 2.2 : 1) * FPS * size)
  }
  want[want.length - 2] = 4; want[want.length - 1] = 3
  let sum = 0; const long = want.map(v => { const a = Math.round(sum); sum += v; return Math.max(1, Math.round(sum) - a) }), at = [0]; long.forEach((l, i) => at.push(at[i] + l)); const F = at.at(-1)
  const X = await frames(L, long, tick)
  if (cast.say) {
    const more = Array.from({ length: 9 }, () => new Array(F).fill(0)); for (const w of s) if (w.vi) for (let i = w.a; i < w.b; i++) cast.say[sound[i]]?.forEach((v, k) => more[k].fill(v, at[i], at[i + 1]))
    more[0].forEach((v, t) => { if (v) X.voiced[t] = Math.max(X.voiced[t], v) }); more.slice(1).forEach((l, b) => soft(l, .8).forEach((v, t) => { if (Math.abs(v) > .05) for (let m = 0; m < 24; m++) X.h[t * 88 + 2 + m] += v * BANK[b][m] }))
  }
  const own = Array.from(X.high, v => v - cast.zero), on = X.voiced, line = own.slice(), keep = new Uint8Array(F), calm = cast.calm || 1, lifts = s.map(w => ROLE[w.role][1] * calm), mean = lifts.reduce((a, b) => a + b) / s.length
  for (const [i, w] of s.entries()) {
    const a = at[w.a], b = at[w.b]; let first = w.a; while (first < w.b - 1 && !(vowel[first] && !silent[first])) first++; const o = Math.min(at[first] + 1, b - 3)
    if (w.vi) {
      let z = SING[w.role]?.[w.tone].map(v => v > 0 ? v * (cast.soft?.[w.role] || calm) : v * (1 + calm) / 2), end = b; if (z && cast.level && w.tone === 'ngang') { const q = z.reduce((a, b) => a + b) / z.length; z = z.map(v => q + (v - q) * cast.level) } const last = [...on.slice(o, b)].findLastIndex(v => v > .5); if (last >= 0) end = Math.min(b, o + Math.max(3, last + 1)); let m = 0, n = 0; for (let t = a; t < b; t++) if (on[t] > .5) { m += own[t]; n++ } m = n ? m / n : 0
      if (w.parts.length > 1) z = null
      for (let t = o; t < b; t++) { const u = Math.min(1, (t - o) / Math.max(1, end - o - 1)), [wide, tilt] = w.parts.length > 1 ? [1, 0] : STAY[w.tone]; if (z) line[t] = bend(z, u); else { const v = m * .85 + (own[t] - m) * wide + tilt * (u - .5); line[t] = (v > 0 ? v * (1 + calm) / 2 : v) + lifts[i] - mean * .4 } if (cast.own) line[t] = (1 - cast.own) * line[t] + cast.own * own[t] * 1.08; keep[t] = 1 }
    } else for (let t = a; t < b; t++) keep[t] = 1
  }
  // between the kept stretches the voice glides
  let p = keep.indexOf(1); line.fill(line[p], 0, p); for (let t = p + 1; t < F; t++) if (keep[t]) { for (let k = p + 1; k < t; k++) line[k] = line[p] + (line[t] - line[p]) * (k - p) / (t - p); p = t } line.fill(line[p], p)
  let seed = 7; const dice = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647 - .5 }, wobble = (s, size) => { const r = soft(Array.from({ length: F }, dice), s), q = Math.sqrt(r.reduce((a, b) => a + b * b, 0) / F); return r.map(v => v / q * size) }, w1 = wobble(12, .3), w2 = wobble(1.2, .1), goal = soft(line, 1.3).map((v, t) => knee(v, -7.5, cast.top || 10.5, cast.press) + w1[t] + w2[t])
  const off = soft(goal.map((v, t) => v - own[t]), .8), raise = cast.up - 12 * Math.log2(size) + (style === 'loud' ? cast.shout || 3 : 0), high = Float32Array.from(X.high, (v, t) => v + off[t] + raise)
  for (let t = 0; t < F; t++) cast.tone.forEach((c, m) => { X.h[t * 88 + 2 + m] += c })
  let voice = cast; if (cast.rattle) { const c = new Float32Array(F).fill(cast.creak); for (const w of s) if (w.vi && /^(nga|nang|hoi)/.test(w.tone)) c.fill(cast.rattle, at[w.a], at[w.b]); voice = { ...cast, creak: c } }
  const y = await render(X, high, voice, tick)
  // loudness, word by word
  const power = w => { const l = []; for (let t = at[w.a]; t < at[w.b]; t++) { let q = 0; for (let k = -120; k < HOP + 120; k++) q += (y[t * HOP + k] || 0) ** 2; l.push(q / (HOP + 240)) } l.sort((a, b) => a - b); return 10 * Math.log10(l[Math.floor(l.length * .85)] + 1e-12) }
  const db = s.map(w => ROLE[w.role][2] * (w.vi ? .85 : .5)), have = s.map(power), diff = db.map((v, i) => v - have[i]), avg = diff.reduce((a, b) => a + b) / s.length, g = new Array(F).fill(0), x = [], v = []
  s.forEach((w, i) => { x.push(at[w.a] + 1, at[w.b] - 1); const q = clamp(diff[i] - avg, -9, 9); v.push(q, q) }); for (let t = 0, i = 0; t < F; t++) { while (i < x.length - 1 && x[i + 1] < t) i++; g[t] = t <= x[0] ? v[0] : i >= x.length - 1 ? v.at(-1) : v[i] + (v[i + 1] - v[i]) * clamp((t - x[i]) / Math.max(1, x[i + 1] - x[i]), 0, 1) }
  const dip = new Array(F).fill(0); if (cast.fade) for (const w of s) if (/ask|call|end|after/.test(w.role) && (w.rest || w === s.at(-1))) for (let a = at[w.a], b = at[w.b], t = a; t < b; t++) dip[t] = -cast.fade * Math.max(0, ((t - a) / (b - a) - .4) / .6)     // calls and questions die away
  sound.forEach((c, i) => { if (c === 'ɗ' && !cast.say) for (let t = at[i]; t < at[i + 1] - 1; t++) dip[t] = -9 }); const G = soft(g, 2.2), D = soft(dip, .6), out = new Float32Array(y.length)
  for (let k = 0; k < y.length; k++) { const t = k / HOP - .5, i = clamp(Math.floor(t), 0, F - 2), u = clamp(t - i, 0, 1); out[k] = .4 * y[k] * 10 ** ((G[i] + D[i] + (G[i + 1] + D[i + 1] - G[i] - D[i]) * u) / 20) }
  // vowels a little darker above 4 kHz; S, T, K, F and H stay as sharp as they are
  const c = 1 - Math.exp(-2 * Math.PI * 4200 / RATE), run = x => { let a = 0, b = 0; for (let k = 0; k < x.length; k++) { a += c * (x[k] - a); b += c * (a - b); x[k] = b } return x.reverse() }, low = run(run(Float64Array.from(out))), sung = soft(Array.from(on), 1.2)
  for (let k = 0; k < out.length; k++) { const t = clamp(k / HOP - .5, 0, F - 1), i = Math.min(F - 2, Math.floor(t)); out[k] -= .55 * (sung[i] + (sung[i + 1] - sung[i]) * (t - i)) * (out[k] - low[k]) }
  return size === 1 ? out : resample(out, RATE * size)
}
