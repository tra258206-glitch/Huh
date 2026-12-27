// letters.js: when is each letter of the sentence spoken?
//
// The sentence is already known (typed or picked), so nothing has to be "recognised".
//   1. a small neural network says, for every 10 ms, which of 27 sounds it hears        hear()
//   2. the spelling is turned into the sounds each letter may stand for, or silence     spell()
//   3. the Viterbi algorithm finds the best way to lay the letters along the recording  time()
// The network was trained on synthetic voices only (LibriTTS speakers and espeak-ng) and never leaves the page.

import { RATE, HOP, fft } from './ear.js'
import { WEIGHTS } from './weights.js'

const SOUNDS = '_iea@oumnNlrwjbdgptkfsSvzhx', BANDS = 28, WIN = 480, NFFT = 1024
const erb = f => 21.4 * Math.log10(4.37e-3 * f + 1)

/** Power in 28 bands from 100 to 7600 Hz, every 10 ms, evened out so that microphone and loudness do not matter. */
export function features(x) {
  const n = Math.max(1, Math.ceil(x.length / HOP)), lo = erb(100), step = (erb(7600) - lo) / (BANDS - 1), P = new Float64Array(n * BANDS), re = new Float64Array(NFFT), im = new Float64Array(NFFT), tot = new Float64Array(n)
  const sums = new Float64Array(BANDS), at = Array.from({ length: NFFT / 2 + 1 }, (_, k) => { const p = (erb(k * RATE / NFFT) - lo) / step, i = Math.floor(p), f = p - i; if (i >= 0 && i < BANDS) sums[i] += 1 - f; if (i + 1 >= 0 && i + 1 < BANDS) sums[i + 1] += f; return [i, f] })
  for (let t = 0; t < n; t++) {
    re.fill(0); im.fill(0); const s = t * HOP + HOP / 2 - WIN / 2
    for (let i = 0; i < WIN; i++) re[i] = (x[s + i] || 0) * (.5 - .5 * Math.cos(2 * Math.PI * (i + .5) / WIN))
    fft(re, im)
    at.forEach(([i, f], k) => { const p = re[k] * re[k] + im[k] * im[k]; if (i >= 0 && i < BANDS) P[t * BANDS + i] += p * (1 - f) / sums[i]; if (i + 1 >= 0 && i + 1 < BANDS) P[t * BANDS + i + 1] += p * f / sums[i + 1] })
    for (let b = 0; b < BANDS; b++) tot[t] += P[t * BANDS + b]
  }
  const ref = Float64Array.from(tot).sort()[Math.floor(.95 * (n - 1))], mean = new Float64Array(BANDS); let m = 0
  for (let i = 0; i < P.length; i++) P[i] = 10 * Math.log10(P[i] + ref / BANDS * 1e-6 + 1e-30)
  for (let t = 0; t < n; t++) if (tot[t] > ref * 10 ** -3.5) { m++; for (let b = 0; b < BANDS; b++) mean[b] += P[t * BANDS + b] }
  const out = new Float32Array(n * BANDS); for (let i = 0; i < P.length; i++) out[i] = Math.min(3, Math.max(-4, (P[i] - mean[i % BANDS] / (m || 1)) / 12))
  return { n, x: out }
}

let layers = null
function unpack() {
  const bin = atob(WEIGHTS), u = Uint8Array.from(bin, c => c.charCodeAt(0)), v = new DataView(u.buffer); let o = 1; layers = []
  for (let l = 0; l < u[0]; l++) {
    const [from, to, k, dil] = u.subarray(o, o + 4); o += 4; const w = new Float32Array(from * to * k), b = new Float32Array(to)
    for (let c = 0; c < to; c++) { const s = v.getFloat32(o, true); b[c] = v.getFloat32(o + 4, true); o += 8; for (let i = 0; i < from * k; i++) w[c * from * k + i] = v.getInt8(o++) * s }
    layers.push({ from, to, k, dil, w, b })
  }
}
/** Log-probability of every sound in every 10 ms. */
export function hear(x) {
  if (!layers) unpack()
  const f = features(x), n = f.n; let h = f.x
  layers.forEach((l, q) => {
    const y = new Float32Array(n * l.to), half = (l.k - 1) / 2, last = q === layers.length - 1
    for (let t = 0; t < n; t++) for (let c = 0; c < l.to; c++) {
      let s = l.b[c], w = c * l.from * l.k
      for (let i = 0; i < l.from; i++) for (let k = 0; k < l.k; k++, w++) { const u = t + (k - half) * l.dil; if (u >= 0 && u < n) s += l.w[w] * h[u * l.from + i] }
      y[t * l.to + c] = last ? s : Math.max(0, s) + (q ? h[t * l.to + c] : 0)
    }
    h = y
  })
  const C = SOUNDS.length
  for (let t = 0; t < n; t++) { let m = -1e9, s = 0; for (let c = 0; c < C; c++) m = Math.max(m, h[t * C + c]); for (let c = 0; c < C; c++) s += Math.exp(h[t * C + c] - m); const z = m + Math.log(s); for (let c = 0; c < C; c++) h[t * C + c] -= z }
  return { n, p: h }
}

// ───────────────────────────────────────────────────────── from spelling to possible sounds
// "a|b" = either; two characters = one after the other; nothing after | = the letter may be silent. V = any vowel.

const EN = {
  tch: 'tS', dge: 'dz', tion: 'S@n|S@n', sion: 'z@n|S@n', ture: 'tS@|tS@r', ough: 'V|Vf|', augh: 'V|Vf', igh: 'ai|V',
  ch: 'tS|k|S', sh: 'S', th: 'f|v|t|d', ph: 'f', gh: '|g|f', wh: 'w|h', ck: 'k', ng: 'N|Ng|nz', nk: 'Nk', qu: 'kw|k', ss: 's|S|z', ll: 'l', mm: 'm', nn: 'n', pp: 'p', bb: 'b', dd: 'd', ff: 'f', tt: 't|d', gg: 'g|dz', cc: 'k|ks', rr: 'r', zz: 'z|ts', sc: 'sk|s', mb: 'm|mb',
  b: 'b|', c: 'k|s|S', d: 'd|t|', f: 'f|v', g: 'g|dz|z|', h: 'h|', j: 'dz', k: 'k|', l: 'l|', m: 'm', n: 'n|N|', p: 'p|', q: 'k', r: 'r|', s: 's|z|S|', t: 't|d|tS|', v: 'v', w: 'w|', x: 'ks|gz|z', z: 'z|s', "'": '|', '-': '|',
}
const VI = {
  ngh: 'N', ng: 'N', nh: 'n|nj', th: 't|th', tr: 'tS|t', ch: 'tS|t|S', kh: 'x|k|h', ph: 'f', gh: 'g', gi: 'z|j|zi', qu: 'kw|w|k', b: 'b', c: 'k', d: 'z|j', đ: 'd', g: 'g', h: 'h', k: 'k', l: 'l', m: 'm', n: 'n', p: 'p|b', r: 'z|r', s: 's|S', t: 't', v: 'v|j', x: 's',
}
const VI_END = { ng: 'N|m', nh: 'n|N', ch: 'k|t|_', c: 'k|p|_', t: 't|k|_', p: 'p|_', m: 'm', n: 'n|N' }
const VI_VOWEL = { a: 'a|@', ă: 'a', â: '@', e: 'e|a', ê: 'e|@', i: 'i|j', o: 'o|u|w', ô: 'o|@', ơ: '@', u: 'u|w', ư: '@|i|u', y: 'i|j|e' }
const plain = s => s.normalize('NFD').replace(/[\u0300\u0301\u0303\u0309\u0323]/g, '').normalize('NFC')   // takes the tone marks off, keeps â ơ đ …

/** Digits stand for whole words, so they are written out the way people say them: "6h30" becomes "sáu giờ rưỡi", "7:15" becomes "seven fifteen". */
const ONES = { vi: 'không một hai ba bốn năm sáu bảy tám chín'.split(' '), en: 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ') }, TENS = '  twenty thirty forty fifty sixty seventy eighty ninety'.split(' ')
const BIG = [[1e9, 'tỉ', 'billion'], [1e6, 'triệu', 'million'], [1e3, 'nghìn', 'thousand']], RANK = { one: 'first', two: 'second', three: 'third', five: 'fifth', eight: 'eighth', nine: 'ninth', twelve: 'twelfth' }
function inVietnamese(n) {
  const one = ONES.vi, a = Math.floor(n / 10), b = n % 10, c = n % 100
  if (n < 10) return one[n]
  if (n < 100) return (a === 1 ? 'mười' : one[a] + ' mươi') + (b ? ' ' + (b === 5 ? 'lăm' : b === 1 && a > 1 ? 'mốt' : one[b]) : '')
  if (n < 1000) return one[Math.floor(n / 100)] + ' trăm' + (c ? (c < 10 ? ' lẻ ' : ' ') + inVietnamese(c) : '')
  const [size, name] = BIG.find(([s]) => n >= s), rest = n % size; return inVietnamese(Math.floor(n / size)) + ' ' + name + (rest ? (rest < 100 ? ' không trăm' + (rest < 10 ? ' lẻ ' : ' ') : ' ') + inVietnamese(rest) : '')
}
function inEnglish(n) {
  if (n < 20) return ONES.en[n]
  if (n < 100) return TENS[Math.floor(n / 10)] + (n % 10 ? ' ' + ONES.en[n % 10] : '')
  if (n < 1000) return ONES.en[Math.floor(n / 100)] + ' hundred' + (n % 100 ? ' and ' + inEnglish(n % 100) : '')
  const [size, , name] = BIG.find(([s]) => n >= s), rest = n % size; return inEnglish(Math.floor(n / size)) + ' ' + name + (rest ? (rest < 100 ? ' and ' : ' ') + inEnglish(rest) : '')
}
/** Short forms that everybody says in full: units, money, and the way teenagers type. */
const SHORT = {
  vi: [[/(\d)\s*kg(?!\p{L})/giu, '$1 cân'], [/(\d)\s*km(?!\p{L})/giu, '$1 cây số'], [/(\d)\s*m(?!\p{L})/gu, '$1 mét'], [/(\d)\s*°\s*C?(?!\p{L})/gu, '$1 độ'], [/(\d)\s*(?:đ|₫|vnđ|vnd)(?!\p{L})/giu, '$1 đồng'], [/\s*&\s*/g, ' và ']],
  en: [[/\$\s*(\d+(?:\.\d+)?)/g, '$1 dollars'], [/(\d)\s*kg(?!\p{L})/giu, '$1 kilos'], [/(\d)\s*km(?!\p{L})/giu, '$1 kilometers'], [/(\d)\s*lbs?(?!\p{L})/giu, '$1 pounds'], [/(\d)\s*°\s*[CF]?(?!\p{L})/gu, '$1 degrees'], [/\s*&\s*/g, ' and ']],
}
const CHAT = { ko: 'không', k: 'không', hok: 'không', dc: 'được', đc: 'được', j: 'gì', r: 'rồi', vs: 'với', z: 'vậy', v: 'vậy', cx: 'cũng', nx: 'nữa', lm: 'làm', mn: 'mọi người', nma: 'nhưng mà', bjo: 'bây giờ', đt: 'điện thoại', hqua: 'hôm qua', hnay: 'hôm nay', ntn: 'như thế nào', ak: 'à', uk: 'ừ' }
export function inWords(text, lang) {
  const vi = lang === 'vi', whole = vi ? inVietnamese : inEnglish, each = s => [...s].map(d => ONES[lang][d]).join(' '), say = s => s.length > 9 || s.length > 1 && s[0] === '0' ? each(s) : whole(+s)
  let t = text.normalize('NFC').replace(/\d{1,3}(?:[.,]\d{3})+(?!\d)/g, s => s.replace(/[.,]/g, '')).replace(/(\p{L})([,;!?…])(?=\p{L})/gu, '$1$2 '); for (const [short, long] of SHORT[vi ? 'vi' : 'en']) t = t.replace(short, long)
  if (vi) t = t.replace(/(^|[^\p{L}\d])([a-zđ]{1,4})(?![\p{L}\d])/giu, (all, before, w, at) => { const q = CHAT[w.toLowerCase()], big = w === w.toUpperCase(); return !q || big && (at || w.length > 1) ? all : before + (w[0] === w[0].toUpperCase() ? q[0].toUpperCase() + q.slice(1) : q) })
  const swap = (what, by) => { t = t.replace(what, (...m) => { const at = m.findIndex(x => typeof x === 'number'); return /\d/.test(t[m[at] - 1] || '') ? m[0] : by(...m.slice(1, at)) }) }      // never starts in the middle of a number
  if (vi) {
    swap(/(1)\/(2)(?!\d)/g, () => 'nửa'); swap(/(\d{1,2})\s*(?:h|g|giờ|:)\s*(\d{2})(?!\d)/giu, (h, m) => `${whole(+h)} giờ${+m ? ' ' + (m === '30' ? 'rưỡi' : whole(+m)) : ''}`)
    swap(/(\d{1,2})\s*[hg](?![\p{L}\d])/giu, h => whole(+h) + ' giờ'); swap(/(\d{1,2})\/(\d{1,2})(?!\d)/g, (d, m) => `${whole(+d)} tháng ${whole(+m)}`)
  } else {
    swap(/(1)\/(2)(?!\d)/g, () => 'half'); swap(/(\d{1,2}):(\d{2})(?!\d)/g, (h, m) => `${whole(+h)} ${+m ? (m[0] === '0' ? 'oh ' : '') + whole(+m) : "o'clock"}`)
    t = t.replace(/(\d+)(?:st|nd|rd|th)\b/gi, (_, n) => whole(+n).replace(/[a-z]+$/, w => RANK[w] || w.replace(/y$/, 'ie') + 'th'))
  }
  t = t.replace(/(\d)\s*k(?![\p{L}\d])/giu, `$1 ${vi ? 'nghìn' : 'thousand'}`).replace(/(\d)\s*%/g, `$1 ${vi ? 'phần trăm' : 'percent'}`).replace(/(\d+)[.,](\d+)/g, (_, a, b) => `${say(a)} ${vi ? 'phẩy' : 'point'} ${each(b)}`)
  t = t.replace(/\d(?=\p{L})|\p{L}(?=\d)/gu, '$& ').replace(/\d+/g, say); return /^\d/.test(text) ? t[0].toUpperCase() + t.slice(1) : t
}

/** Split one word into letter groups, each with the sounds it may stand for. */
function spellWord(word, lang) {
  const w = plain(word.toLowerCase()), real = [...word.normalize('NFC')], out = [], put = (n, say, vowel) => { out.push({ text: real.slice(out.at, out.at + n).join(''), say, vowel }); out.at += n }; out.at = 0
  const c = [...w], vowel = lang === 'vi' ? ch => ch in VI_VOWEL : ch => 'aeiouy'.includes(ch)
  while (out.at < c.length) {
    const i = out.at, rest = c.slice(i).join('')
    if (lang === 'vi') {
      const seen = out.some(u => u.vowel), table = seen ? VI_END : VI, k = [3, 2, 1].find(n => rest.length >= n && table[rest.slice(0, n)] && !(rest.startsWith('gi') && n === 2 && !vowel(rest[2] || ''))) // "gì" keeps its i
      if (k && !(vowel(c[i]))) put(k, table[rest.slice(0, k)])
      else if (vowel(c[i])) put(1, VI_VOWEL[c[i]], true)
      else put(1, EN[c[i]] || '|')
      continue
    }
    const k = [4, 3, 2].find(n => rest.length >= n && EN[rest.slice(0, n)])
    if (i === 0 && /^(kn|wr|gn|ps)/.test(w)) put(2, { kn: 'n', wr: 'r', gn: 'n', ps: 's' }[w.slice(0, 2)])
    else if (k) put(k, EN[rest.slice(0, k)], /^(ough|augh|igh)/.test(rest))
    else if (c[i] === 'y' && i === 0 && c.length > 1) put(1, 'j')
    else if (vowel(c[i])) {
      let n = 1; while (i + n < c.length && (vowel(c[i + n]) || (c[i + n] === 'w' && !vowel(c[i + n + 1] || '')))) n++
      const s = c.slice(i, i + n).join(''), end = i + n === c.length
      const seen = out.some(u => u.vowel), tail = /^e(d|s)?$/.test(rest) && seen
      if (tail) put(1, rest === 'ed' && /[td]/.test(c[i - 1]) || rest === 'es' && /[szxh]/.test(c[i - 1]) ? 'V|' : '|V', true)   // name, asked, washes
      else if (n > 1 && /[iouy][aeo]/.test(s)) put(n, 'V|VV|VjV|VwV', true)                               // lion, quiet, going
      else put(n, n > 1 ? 'V|VV' : c[i] === 'u' ? 'V|jV|' : c[i] === 'y' || c[i] === 'i' ? 'V|VV|j' : 'V|VV|', true)
    } else put(1, EN[c[i]] || '|')
  }
  delete out.at; return out
}
/** The sentence as words, each with its letter groups. Marks between words are kept so that it can be shown again as it was. */
export function spell(text, lang) {
  return text.normalize('NFC').split(/\s+/).filter(Boolean).map(token => {
    const m = token.match(/^([^\p{L}\p{N}]*)(.*?)([^\p{L}\p{N}]*)$/u)
    const units = m[2] ? spellWord(m[2], lang) : []; units.forEach(u => { u.faint = !u.vowel && /^[ptkfsSxh]/.test(u.say) && !u.say.includes('_') })   // made of breath, not of voice: the first to get lost
    return { before: m[1], word: m[2], after: m[3], units }
  }).filter(w => w.word || w.before || w.after)
}

// ───────────────────────────────────────────────────────── laying the letters along the recording

const SILENT = 5, OTHER = .6                                                 // cost of skipping a letter, and of a less usual reading
/** Give every letter group of `words` its start and end in seconds (from, to). Silent letters get from = to. */
export function time(words, heard) {
  const { n: T, p } = heard, C = SOUNDS.length, node = [], units = words.flatMap(w => w.units)
  const push = (set, unit, prev, hold) => node.push({ set, unit, prev, hold }) - 1   // prev: [[node, cost], …]; hold: may last longer than one step
  let tails = [[push([0], null, [], true), 0]]                                       // every sentence starts in silence
  for (const w of words) {
    for (const u of w.units) {
      const next = []
      u.say.split('|').forEach((alt, a) => {
        if (!alt) return next.push(...tails.map(([q, c]) => [q, c + (a ? SILENT : 0)]))
        let ends = tails.map(([q, c]) => [q, c + (a ? OTHER : 0)])
        for (const ch of alt) { const set = ch === 'V' ? [1, 2, 3, 4, 5, 6] : [SOUNDS.indexOf(ch)], i = push(set, u, ends, false); ends = [[push(set, u, [[i, 0]], true), 0]] }
        next.push(...ends)
      })
      tails = next
    }
    if (w.units.length) tails = [...tails, [push([0], null, tails, true), .5]]       // a breath between words is allowed
  }
  const S = node.length, back = new Int16Array(T * S).fill(-1); let D = new Float64Array(S).fill(-1e9)
  const say = (s, t) => { let m = -1e9; for (const c of node[s].set) m = Math.max(m, p[t * C + c]); return m }
  node.forEach((q, s) => { const from = q.prev.find(([a]) => a === 0); if (!s || from) D[s] = say(s, 0) - (from?.[1] || 0) })
  for (let t = 1; t < T; t++) {
    const E = new Float64Array(S)
    for (let s = 0; s < S; s++) { const q = node[s]; let m = q.hold ? D[s] : -1e9, a = s; for (const [r, c] of q.prev) if (D[r] - c > m) { m = D[r] - c; a = r } E[s] = m + say(s, t); back[t * S + s] = a }
    D = E
  }
  let s = 0, best = -1e18; for (const [q, c] of tails) if (D[q] - c > best) { best = D[q] - c; s = q }
  units.forEach(u => { u.from = u.to = null }); const dt = HOP / RATE
  for (let t = T - 1; t >= 0; t--) { const u = node[s].unit; if (u) { u.from = t * dt; u.to ??= (t + 1) * dt } if (t) s = back[t * S + s] }
  let last = 0; units.forEach(u => { u.silent = u.from === null; if (u.silent) u.from = u.to = last; else last = u.to })
  let free = 0; for (let t = 0; t < T; t++) { let m = -1e9; for (let c = 0; c < C; c++) m = Math.max(m, p[t * C + c]); free += m }
  return { units, score: (best - free) / T }                                         // near 0: the recording fits the sentence; far below: something else was said
}
