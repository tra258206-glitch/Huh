// app.js: the page. Records a sentence, lets its letters sink to where they reach, and keeps the room and the numbers in step.

import { RATE, NORMAL_LEVEL, HEARING, analyse, resample, reach, strength, listen, tune, curve, place as deep, pitch, pitchAt } from './ear.js'
import { spell, hear, time, inWords } from './letters.js'
import { TEXT, SOURCES, SAMPLES, NEWS, guesses, language } from './words.js'

const $ = s => document.querySelector(s), el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter(k => k != null)); return e }
const store = { get: k => { try { return localStorage.getItem('huh-' + k) } catch { return null } }, set: (k, v) => { try { localStorage.setItem('huh-' + k, v) } catch { /* private window */ } } }

let lang = store.get('lang') || (navigator.language?.startsWith('vi') ? 'vi' : 'en'), T = TEXT[lang]
let text = T.sentences[0], tongue = lang, words = [], takes = {}, now = 'sample'          // takes: sample, normal, loud, clear → { x, a, words, … }
let scene = { far: 4, back: true, next: false, tv: true }, who = 'moderate', own = [35, 35, 40, 50, 60, 65]
let talker = store.get('talker')                                                              // who speaks, 'girl' or 'boy'; until you choose, a girl in English and a boy in Vietnamese
const speaker = () => talker === 'girl' || talker === 'boy' ? talker : lang === 'vi' ? 'boy' : 'girl'
const OWN_HZ = [250, 500, 1000, 2000, 4000, 8000]
const hearing = () => who === 'own' ? OWN_HZ.map((f, i) => [f, own[i]]) : HEARING[who]
const note = s => { $('#note').textContent = s || '' }

// ───────────────────────────────────────────────────────── how much of each letter reaches her

/** What louder and slower are compared with: your own voice if you have recorded it, otherwise the computer's. It counts as 62 dB at one metre. */
const usual = () => takes.normal ? 'normal' : 'sample', gain = () => NORMAL_LEVEL - takes[usual()].a.level
/** Share of every letter group that gets through (0 to 1), and the average over the sounds of the sentence. */
function measure(style, where) {
  const take = takes[style], r = reach(take.a, gain(), where, hearing()), units = take.words.flatMap(w => w.units), got = units.map(u => u.silent ? null : r.share(u.from, u.to)), said = got.filter(g => g !== null)
  for (const w of take.words) for (const u of w.units) if (u.silent) { const i = units.indexOf(u), k = w.units.indexOf(u); got[i] = (k ? got[i - 1] : got.slice(i).find(g => g !== null)) ?? 0 }
  return { got, all: said.reduce((s, g) => s + g, 0) / (said.length || 1), sii: r.sii }
}
const percent = s => Math.round(s * 100)

// ───────────────────────────────────────────────────────── the sentence on the wall

let boxes = []
function letters() {
  const p = $('#sentence'), shown = takes[now]?.words || spell(text, tongue); words = shown; boxes = []; p.textContent = ''; p.lang = tongue; p.setAttribute('aria-label', text)
  for (const w of shown) {
    const box = el('span', { className: 'word' }), put = (s, mark) => { const i = el('i', {}, s), u = el('span', { className: 'u' + (/[ạậặẹệịọộợụựỵ]/i.test(s) ? ' dot' : '') }, i); u.dataset.t = s; box.append(u); if (!mark) boxes.push(u) }
    if (w.before) put(w.before, true); w.units.forEach(u => put(u.text)); if (w.after) put(w.after, true); p.append(box, ' ')
  }
  fit(); spread()
}
/** As large as the wall allows: two or three lines. */
function fit() {
  const p = $('#sentence'), wide = innerWidth >= 820, room = innerHeight * (wide ? innerHeight < 800 ? .31 : .36 : innerHeight < 700 ? .285 : .305); let size = wide ? 150 : 76
  for (; size > 26; size -= 2) { p.style.setProperty('--size', size + 'px'); if (p.scrollHeight <= room && p.scrollWidth <= p.clientWidth + 1 && [...p.children].every(w => w.offsetWidth <= p.clientWidth)) break }
}
const raise = (box, s) => { box.style.setProperty('--s', s.toFixed(3)); box.classList.toggle('full', s > .93) }

/** Where the two of you are, and what the buttons in the room say. */
function stage() {
  $('#tv').setAttribute('aria-pressed', scene.tv); $('#tvLabel').textContent = scene.tv ? T.tvOff : T.tvOn; $('#turn').hidden = !scene.back
  const you = $('#you'); you.classList.toggle('back', scene.back); $('#room').style.setProperty('--x', place()); const where = scene.next ? T.next : T.m(scene.far < 1 ? scene.far.toFixed(1) : String(Math.round(scene.far * 2) / 2)); $('#tape span').textContent = where
  you.setAttribute('aria-label', T.you); you.setAttribute('aria-valuenow', Math.round(place())); you.setAttribute('aria-valuetext', where)
}
let result = null
function show(calm = true) {
  stage(); if (!takes[now]) return
  result = measure(now, scene); boxes.forEach((b, i) => raise(b, result.got[i])); const p = percent(result.all), mood = result.sii < .3 ? 0 : result.sii < .45 ? 1 : 2, bubble = $('#bubble')
  if (bubble.textContent !== T.huh[mood]) { bubble.textContent = T.huh[mood]; bubble.classList.remove('pop'); void bubble.offsetWidth; bubble.classList.add('pop') }
  $('#gran').classList.toggle('ok', mood === 2)
  const v = $('#verdict'), list = Object.keys(takes); v.innerHTML = T.verdict(p) + (now === 'sample' ? `<small>${T.sample}</small>` : '')
  if (list.length > 1) v.append(el('span', { className: 'takes' }, ...list.map(k => { const b = el('button', { type: 'button', onclick: () => { halt(); now = k; letters(); show() } }, `${T.style[k]} ${percent(measure(k, scene).all)}%`); b.setAttribute('aria-pressed', k === now); return b })))
  ear(); clearTimeout(later); later = setTimeout(() => { moves(); brain() }, calm ? 0 : 160)
}
let later = 0

// ───────────────────────────────────────────────────────── the room

const LEFT = 24, DOOR = 8, FAR = 4, NEAR = .3                                                      // 4 m away stands at 24 % of the width, 0.3 m right in front of her chair
const chair = () => { const g = $('#gran'); return (g.offsetLeft - g.offsetWidth / 2 - 3) / $('#room').clientWidth * 100 }
const place = () => scene.next ? DOOR : LEFT + (FAR - scene.far) / (FAR - NEAR) * (chair() - LEFT)
function walk(x) { const right = chair(); scene.next = x < 16; scene.far = scene.next ? FAR : FAR - (Math.min(right, Math.max(LEFT, x)) - LEFT) / (right - LEFT) * (FAR - NEAR) }
function go(to) { halt(); const y = $('#you'); for (const q of [y, $('#tape'), $('#turn')]) { q.classList.add('glide'); setTimeout(() => q.classList.remove('glide'), 650) } Object.assign(scene, to); show() }
{
  const you = $('#you'); let from = null
  you.addEventListener('pointerdown', e => { you.setPointerCapture(e.pointerId); from = { x: e.clientX, moved: false, at: place() } })
  you.addEventListener('pointermove', e => { if (!from) return; if (Math.abs(e.clientX - from.x) > 5) from.moved = true; if (from.moved) { walk(from.at + (e.clientX - from.x) / $('#room').clientWidth * 100); note(''); halt(); show(false) } })
  const up = () => { if (from && !from.moved) { scene.back = !scene.back; halt(); show() } from = null }
  you.addEventListener('pointerup', up); you.addEventListener('pointercancel', () => { from = null })
  you.addEventListener('keydown', e => { const d = { ArrowRight: 3, ArrowUp: 3, ArrowLeft: -3, ArrowDown: -3 }[e.key]; if (d) { let x = place() + d; if (d > 0 && scene.next) x = LEFT; if (d < 0 && x < LEFT) x = DOOR; walk(x); show(); e.preventDefault() } else if (e.key === 'Enter' || e.key === ' ') { scene.back = !scene.back; show(); e.preventDefault() } })
  $('#tv').onclick = () => { scene.tv = !scene.tv; note(''); halt(); show() }
  $('#turn').onclick = () => { scene.back = false; note(''); halt(); show() }
}

// ───────────────────────────────────────────────────────── what helps

const BESIDE = { next: false, far: .3 }
function options() {
  const here = measure(now, scene).all, rows = [], add = (id, to) => rows.push({ id, to, after: measure(now, { ...scene, ...to }).all })
  if (scene.next) add('here', { next: false, far: 4 }); if (scene.next || scene.far > .6) add('side', BESIDE)
  if (scene.tv) add('tv', { tv: false }); if (scene.back) add('turn', { back: false })
  rows.sort((a, b) => b.after - a.after); if (rows.length > (scene.next ? 2 : 1)) add('all', { ...BESIDE, tv: false, back: false }); return { here, rows }
}
function gauge(before, after) { const g = el('div', { className: 'gauge' }), a = el('i'), b = el('i'); a.style.width = Math.min(before, after) * 100 + '%'; b.style.left = before * 100 + '%'; b.style.width = Math.max(0, after - before) * 100 + '%'; g.append(a, b); return g }
function moves() {
  const { here, rows } = options(), list = $('#moves ol'); list.textContent = ''
  const row = (name, before, after, detail, button) => list.append(el('li', {}, el('b', {}, name), after == null ? null : gauge(before, after), after == null ? null : el('small', {}, el('strong', {}, `${percent(before)}% → ${percent(after)}%`), detail ? ' ' + detail : ''), button))
  for (const r of rows) row(T[r.id], here, r.after, r.id === 'turn' ? T.lips : '', el('button', { type: 'button', className: 'go', onclick: () => { go(r.to); scrollTo({ top: 0, behavior: 'smooth' }) } }, T.go))
  if (!rows.length) list.append(el('li', {}, T.best))
  const base = measure(usual(), scene).all, mine = !!takes.normal                                    // with your own voice you record these two, otherwise the computer reads again
  for (const style of ['loud', 'clear']) row(T[style], base, takes[style] ? measure(style, scene).all : null, takes[style] ? compare(style) : '', el('button', { type: 'button', className: mine ? 'go rec' : 'go', onclick: () => mine ? record(style) : again(style) }, mine ? T.rec : T.go))
  const foot = $('#movesFoot'); foot.textContent = ''; foot.append(el('button', { type: 'button', className: 'go', onclick: keep }, T.card)); foot.append(el('button', { type: 'button', className: 'go', onclick: copy }, T.copy))
}
/** Louder by how much, and did the faint consonants keep up with the vowels? Slower by how much, and how much time is that for every word? */
function compare(style) {
  const a = takes[usual()], b = takes[style], round = Math.round, all = t => t.words.flatMap(w => w.units)
  const rise = (kind, lo, hi) => { const q = all(b), d = all(a).map((u, i) => u[kind] && !u.silent && !q[i].silent ? strength(b.a, q[i].from, q[i].to, lo, hi) - strength(a.a, u.from, u.to, lo, hi) : null).filter(x => x !== null).sort((x, y) => x - y); return d.length ? round(d[d.length >> 1]) : 0 }
  if (style === 'loud') return T.louder(round(b.a.level - a.a.level), rise('vowel', 160, 1000), rise('faint', 2000, 8000))
  return T.slower(round((1 - a.length / b.length) * 100), round((b.length - a.length) / a.words.filter(w => w.units.length).length * 100) * 10)
}
async function copy() {
  const lines = [text, T.who[who][0] + '. ' + (scene.next ? T.next : T.m(scene.far.toFixed(1))) + (scene.tv ? ', TV' : ''), ...[usual(), 'loud', 'clear'].filter(k => takes[k]).map(k => `${T.style[k]}: ${percent(measure(k, scene).all)}%` + (k === usual() ? '' : '. ' + compare(k))), ...options().rows.map(r => `${T[r.id]}: ${percent(options().here)}% → ${percent(r.after)}%`)]
  try { await navigator.clipboard.writeText(lines.join('\n')) } catch { const a = el('textarea', { value: lines.join('\n') }); document.body.append(a); a.select(); document.execCommand('copy'); a.remove() }
  $('#movesFoot button:last-child').textContent = T.copied
}

/** One picture for the family chat: the same sentence from across the room and right beside her. */
async function keep() {
  const W = 1080, H = 1350, c = el('canvas', { width: W, height: H }), g = c.getContext('2d'), css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim(), style = usual(), words = takes[style].words
  const say = (s, x, y, size, color, font = 'Phudu', weight = 800) => { g.font = `${weight} ${size}px ${font}`; g.fillStyle = color; g.fillText(s, x, y) }
  g.fillStyle = css('--wall'); g.fillRect(0, 0, W, H); g.fillStyle = css('--dado'); g.fillRect(0, 985, W, H); g.fillStyle = css('--deep'); g.fillRect(0, 985, W, 10); g.fillStyle = '#e9f5ee'; g.fillRect(0, 995, W, 7)
  const wall = (label, where, top) => {
    const { got, all } = measure(style, where); say(label, 60, top + 30, 34, css('--ink'), 'Lexend', 500); g.textAlign = 'right'; say(percent(all) + '%', W - 60, top + 34, 60, css('--ink'), 'Lexend', 700); g.textAlign = 'left'
    let size = 118, lines; const w = s => g.measureText(s.toUpperCase()).width
    for (; ; size -= 3) { g.font = `800 ${size}px Phudu`; lines = [[]]; let x = 0; for (const q of words) { const l = w(q.before) + q.units.reduce((s, u) => s + w(u.text), 0) + w(q.after); if (x && x + l > W - 120) { lines.push([]); x = 0 } lines[lines.length - 1].push(q); x += l + size * .26; if (l > W - 120) x = 1e4 } if (size < 50 || lines.length < 3 && x < 1e4) break }
    let i = 0, y = top + 50 + size * 1.1
    for (const line of lines) {
      let x = 60; g.fillStyle = css('--dado'); g.fillRect(60, y + 5, W - 120, 8)
      const put = (s, up) => { const t = s.toUpperCase(); g.font = `800 ${size}px Phudu`; g.fillStyle = '#12332b22'; g.fillText(t, x, y); g.save(); g.beginPath(); g.rect(x - 6, y - size * 1.4, w(s) + 12, size * 1.4 + 5); g.clip(); g.fillStyle = css('--red'); g.fillText(t, x, y + (1 - up) * size * .8); g.restore(); x += w(s) }
      for (const q of line) { if (q.before) put(q.before, 1); for (const u of q.units) put(u.text, got[i++]); if (q.after) put(q.after, 1); x += size * .26 }
      y += size * 1.3
    }
  }
  say(T.cardT, 60, 112, 76, css('--red')); wall(T.cardFar, { far: 4, tv: true, back: true }, 170); wall(T.cardNear, { far: .3 }, 575)
  const picture = async (svg, x, y, w, h) => { const i = new Image(); i.src = 'data:image/svg+xml,' + encodeURIComponent(svg); await i.decode(); g.drawImage(i, x, y, w, h) }, defs = document.querySelector('defs').outerHTML, gran = $('#gran svg').cloneNode(true); gran.querySelector('.lost').remove()
  await picture(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="72">${defs}<rect width="100%" height="100%" fill="url(#tile)"/></svg>`, 0, H - 72, W, 72); await picture(`<svg xmlns="http://www.w3.org/2000/svg" width="180" height="352" viewBox="40 10 90 176">${defs}${gran.innerHTML}</svg>`, 860, 926, 180, 352)
  T.cardRules.forEach((s, i) => say(s, 60, 1066 + i * 58, 38, '#fff', 'Lexend', 600)); if (location.protocol === 'https:') say((location.host + location.pathname).replace(/\/(index\.html)?$/, ''), 60, 1252, 27, '#cbe6d6', 'Lexend', 500)
  const blob = await new Promise(r => c.toBlob(r, 'image/png')), file = new File([blob], `${T.file}.png`, { type: 'image/png' })
  const save = () => { const a = el('a', { href: URL.createObjectURL(blob), download: file.name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000) }
  if (!navigator.canShare?.({ files: [file] })) return save()
  try { await navigator.share({ files: [file] }) } catch (e) { if (e.name !== 'AbortError') save() }
}

// ───────────────────────────────────────────────────────── inside her ear

/** The cochlea as a picture: a tube in two and a half turns. at: 0 = the entrance, 1 = the middle, in shares of its length. */
const tube = at => { const u = -Math.log(1 - at * .821) / 1.72, a = Math.PI * (.92 + 5.1 * u), r = 452 * Math.exp(-1.72 * u) + 4; return { x: 571 + Math.cos(a) * r * 1.13, y: 442 + Math.sin(a) * r, a, wide: 60 * Math.exp(-1.42 * u) + 5 } }
const shape = (tag, props, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in props) e.setAttribute(k, props[k]); if (text) e.textContent = text; return e }
const CELLS = 66, mix = (a, b, k) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k))})`; let cells = [], spots = [], ears = ''
function spiral() {
  const svg = shape('svg', { viewBox: '0 0 992 768', role: 'img', 'aria-label': T.earT }), steps = Array.from({ length: 241 }, (_, i) => tube(i / 240)), wall = k => steps.map(p => [p.x + Math.cos(p.a) * p.wide * k, p.y + Math.sin(p.a) * p.wide * k].map(v => v.toFixed(1)).join(' ')), d = 'M' + [...wall(1), ...wall(-1).reverse()].join('L') + 'Z'
  for (const [color, more] of [['#174f41', 14], ['#f7ecd6', 0]]) { const g = shape('g', { fill: color, stroke: color, 'stroke-width': more }); g.append(shape('path', { d }), ...[steps[0], steps[240]].map(p => shape('circle', { cx: p.x, cy: p.y, r: p.wide }))); svg.append(g) }
  cells = Array.from({ length: CELLS }, (_, i) => { const at = (i + .5) / CELLS, e = shape('path', { 'stroke-linecap': 'round' }); svg.append(e); return { at, e, tilt: i % 2 ? 50 : -40 } }); ears = ''
  svg.append(shape('text', { x: 4, y: 690, class: 'label' }, T.high)); T.low.split(' ').forEach((w, i, l) => svg.append(shape('text', { x: 571, y: 456 + (i - (l.length - 1) / 2) * 42, class: 'label mid' }, w))); svg.append(shape('g', { class: 'spots' })); $('#spiral').replaceChildren(svg); spread()
}
/** Every letter goes where its sound is caught best; the same letter only once, and nobody on top of anybody else. */
function spread() {
  const g = $('#spiral .spots'); if (!g) return; g.textContent = ''; spots = []; const take = takes[now]; if (!take) return
  take.words.flatMap(w => w.units).forEach((u, i) => { if (u.silent) return; const t = u.text.toUpperCase(); let s = spots.find(q => q.t === t); if (!s) spots.push(s = { t, all: [], f: 0 }); s.all.push(i); s.f += Math.log(pitch(take.a, gain(), u.from, u.to, u.faint ? .85 : .5)) })
  for (const s of spots) s.at = deep(Math.exp(s.f / s.all.length)); spots.sort((a, b) => a.at - b.at)
  const box = s => { const p = tube(s.at), size = p.wide * [0, 1.7, 1.4, 1.1][Math.min(3, s.t.length)]; return Object.assign(s, { x: p.x, y: p.y, size, w: size * .58 * s.t.length }) }; spots.forEach(box)
  for (let k = 0; k < 300; k++) { let moved = false; for (let i = 0; i < spots.length; i++) for (let j = i + 1; j < spots.length; j++) { const a = spots[i], b = spots[j]; if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < (a.size + b.size) * .42) { a.at = Math.max(.02, a.at - .003); b.at = Math.min(.98, b.at + .003); box(a); box(b); moved = true } } if (!moved) break }
  for (const s of spots) { const at = { x: s.x.toFixed(1), y: s.y.toFixed(1), 'font-size': s.size.toFixed(1) }; s.e = shape('text', at, s.t); g.append(shape('text', { ...at, class: 'gone' }, s.t), s.e) }
}
function ear() {
  const key = who + own; if (key !== ears) { ears = key; for (const { at, e, tilt } of cells) { const p = tube(at), k = Math.min(1, Math.max(0, (curve(hearing(), pitchAt(at)) - 15) / 50)), l = p.wide * .66 * (1 - .5 * k), w = p.wide * .11; e.setAttribute('d', `M${-w} 0L${-w * 1.7} ${l}M0 0V${l}M${w} 0L${w * 1.7} ${l}`); e.setAttribute('stroke', mix([224, 145, 47], [176, 171, 157], k)); e.setAttribute('stroke-width', Math.max(2.6, p.wide * .1)); e.setAttribute('transform', `translate(${p.x - Math.cos(p.a) * p.wide * .95} ${p.y - Math.sin(p.a) * p.wide * .95}) rotate(${p.a * 180 / Math.PI - 90 + k * tilt})`) } }
  for (const s of spots) s.e.style.opacity = Math.min(1, Math.max(0, s.all.reduce((q, i) => q + result.got[i], 0) / s.all.length - .05) / .6)
}

// ───────────────────────────────────────────────────────── what her brain has to guess

function brain() {
  const take = takes[now], units = take.words.flatMap(w => w.units), faint = result.got.filter((_, k) => units[k].faint), hush = faint.length > 0 && faint.reduce((s, g) => s + g, 0) / faint.length < .2
  let i = 0, all = 1, odd = false; const box = $('#reels'); box.textContent = ''
  for (const w of take.words) {
    const got = w.units.map(() => result.got[i++]); if (!w.units.length) continue
    const g = guesses(w, got, tongue, hush); all *= g.count || 1; odd ||= !g.count
    box.append(el('div', { className: 'reel' }, el('b', {}, w.word), ...g.words.slice(0, 5).map(x => el('span', {}, x)), el('small', {}, T.ways(g.count))))
  }
  const big = all >= 1e9 ? T.billion : all >= 1e6 ? T.million((all / 1e6).toLocaleString('en', { maximumSignificantDigits: 2, useGrouping: false })) : (all < 1e4 ? all : +all.toPrecision(2)).toLocaleString(lang === 'vi' ? 'vi-VN' : 'en'); $('#brainP').innerHTML = odd && all === 1 ? T.noCount : T.brainP(odd ? T.atLeast(big) : big, all === 1)
}

// ───────────────────────────────────────────────────────── sound

let ctx = null, playing = null; const cooked = new Map()
const session = type => { try { if (navigator.audioSession) navigator.audioSession.type = type } catch { /* older Safari */ } }   // 'playback': iPhones play even when the ringer is off
const audio = () => { ctx ||= new (window.AudioContext || window.webkitAudioContext)(); if (ctx.state !== 'running') ctx.resume(); return ctx }
function halt() { if (!playing) return; const p = playing; playing = null; try { p.node.stop() } catch { /* already over */ } cancelAnimationFrame(p.frame); $('#sentence').classList.remove('run'); $('#wall').classList.remove('speaking'); $('#playYou').classList.remove('on'); $('#playHer').classList.remove('on'); boxes.forEach((b, i) => { b.classList.remove('now'); if (result) raise(b, result.got[i]) }); spots.forEach(s => s.e.classList.remove('now')) }
const peak = x => { let m = 1e-6; for (const v of x) m = Math.max(m, Math.abs(v)); return m }
/** Her version, a little louder than in real life so that a small loudspeaker can carry it, but always quieter than yours. */
function hers(take, style) {
  const key = [style, take.id, scene.far.toFixed(1), scene.back, scene.next, scene.tv, who, who === 'own' ? own : ''].join(); if (cooked.has(key)) return cooked.get(key)
  const y = listen(take.x, gain(), scene, hearing()), lift = Math.max(0, Math.min(15, take.a.level - analyse(y).level - 2)), g = 10 ** (lift / 20); for (let i = 0; i < y.length; i++) y[i] *= g
  if (cooked.size > 12) cooked.clear(); cooked.set(key, y); return y
}
async function play(side) {
  if (playing?.side === side) return halt(); halt(); const take = takes[now]; if (!take) return; session('playback'); const c = audio(), button = side === 'her' ? $('#playHer') : $('#playYou'); button.classList.add('on'); await new Promise(r => setTimeout(r, 30))
  const x = side === 'her' ? hers(take, now) : take.x, g = Math.min(30, .9 / peak(take.x)), top = peak(x) * g > .98 ? .98 / peak(x) : g, b = c.createBuffer(1, x.length, RATE), node = c.createBufferSource(); b.copyToChannel(Float32Array.from(x, v => v * top), 0); node.buffer = b; node.connect(c.destination)
  const goal = side === 'her' ? result.got : boxes.map(() => 1), units = take.words.flatMap(w => w.units), start = c.currentTime + .08, p = playing = { side, node, frame: 0 }; $('#sentence').classList.add('run'); boxes.forEach(q => raise(q, 0)); node.start(start); node.onended = () => { if (playing === p) setTimeout(() => { if (playing === p) halt() }, 500) }
  const step = () => { if (playing !== p) return; const t = c.currentTime - start; $('#wall').classList.toggle('speaking', t > 0 && t < take.length); units.forEach((u, i) => { raise(boxes[i], t >= u.from ? goal[i] : 0); boxes[i].classList.toggle('now', t >= u.from && t < Math.max(u.to, u.from + .05)) }); for (const s of spots) s.e.classList.toggle('now', s.all.some(i => boxes[i].classList.contains('now'))); p.frame = requestAnimationFrame(step) }; step()
  setTimeout(() => { if (playing === p && c.state !== 'running') halt() }, 900)
}
$('#playYou').onclick = () => play('you'); $('#playHer').onclick = () => play('her')

// ───────────────────────────────────────────────────────── a new take

let count = 0
/** Cut the silence at both ends, find the letters. Returns only a reason if the recording cannot be used. */
function prepare(raw, sr, person) {
  if (person && raw.filter(v => Math.abs(v) > .985).length > 12) return { why: 'clip' }
  let x = resample(raw, sr), a = analyse(x); const top = Math.max(...a.loud), quiet = [...a.loud].sort((p, q) => p - q)[Math.floor(a.n * .1)], on = [...a.loud].map((p, i) => p > Math.max(top * 4e-4, quiet * 4) ? i : -1).filter(i => i >= 0)
  if (on.length < 12 || top < 1e-7 || top / (quiet + 1e-12) < 30) return { why: 'quiet' }
  x = x.slice(Math.max(0, on[0] - 14) * RATE / 100, Math.min(a.n, on[on.length - 1] + 22) * RATE / 100); a = analyse(x)
  const w = spell(text, tongue), heard = hear(x), fit = time(w, heard), said = w.flatMap(q => q.units).filter(u => !u.silent)
  return { x, a, words: w, id: ++count, match: fit.score > -1.5, length: said.length ? said[said.length - 1].to - said[0].from : x.length / RATE }
}
let live = null
async function record(style = 'normal') {
  if (live) return live.stop(); halt()
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) return note(T.err.none)
  let stream, c; session('play-and-record'); audio()
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); c = new (window.AudioContext || window.webkitAudioContext)(); await c.audioWorklet.addModule('mic.js'); await c.resume() } catch { stream?.getTracks().forEach(t => t.stop()); c?.close(); return note(T.err.mic) }
  scrollTo({ top: 0, behavior: 'smooth' }); note(style === 'loud' ? T.loudNow : style === 'clear' ? T.clearNow : ''); const src = c.createMediaStreamSource(stream), tap = new AudioWorkletNode(c, 'tap'), parts = [], levels = []; let n = 0, spoke = 0, still = 0
  const face = $('#say'); face.classList.add('live'); document.body.classList.add('recording'); face.querySelector('span').textContent = T.live; boxes.forEach(b => raise(b, 1))
  tap.port.onmessage = ({ data }) => {
    parts.push(data); n += data.length; const p = data.reduce((s, v) => s + v * v, 0) / data.length, s = data.length / c.sampleRate; levels.push(p); const floor = Math.max(1e-9, [...levels.slice(0, 400)].sort((x, y) => x - y)[Math.floor(Math.min(levels.length, 400) * .15)]), top = levels.reduce((m, v) => Math.max(m, v), 0)
    if (p > floor * 12 && p > top * 2e-3) { spoke += s; still = 0 } else still += s
    face.style.setProperty('--loud', Math.min(1, Math.sqrt(p) * 9)); if (spoke > .3 && still > 1.1 || n / c.sampleRate > 12) live?.stop()
  }
  src.connect(tap); tap.connect(c.destination)
  live = { stop() {
    live = null; tap.port.onmessage = null; stream.getTracks().forEach(t => t.stop()); face.classList.remove('live'); face.querySelector('span').textContent = T.busy; const sr = c.sampleRate; c.close()
    setTimeout(() => {
      const raw = new Float32Array(n); let o = 0; for (const p of parts) { raw.set(p, o); o += p.length }
      const take = n ? prepare(raw, sr, true) : { why: 'quiet' }; document.body.classList.remove('recording'); face.querySelector('span').textContent = takes.normal || !take.why ? T.again : T.say
      if (take.why || !take.match) { if (result) show(); return note(T.err[take.why || 'other']) }
      note(''); document.body.classList.remove('empty', 'loading', 'waiting'); if (style === 'normal') takes = { normal: take }; else takes[style] = take; now = style; letters(); show(); play('her')
    }, 40)
  } }
}
$('#say').onclick = () => record()

// ───────────────────────────────────────────────────────── choosing the sentence, the listener, the language

const voices = {}; let channel = ''
/** The sentences of the list can be heard in a sample voice, so that nobody has to use a microphone to look around. */
async function sample() {
  const i = T.sentences.indexOf(text), code = lang, by = speaker(); if (i < 0) return false
  try {
    voices[code] ||= fetch(`sample-${code}.mp3`).then(r => r.arrayBuffer()).then(d => new Promise((ok, no) => new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 2, 44100).decodeAudioData(d, ok, no)))
    const b = await voices[code], cut = ([from, to]) => b.getChannelData(0).slice(from * b.sampleRate, to * b.sampleRate), take = prepare(cut(SAMPLES[code][by][i]), b.sampleRate); if (channel !== code) { channel = code; tune(resample(cut(NEWS[code]), b.sampleRate)); cooked.clear() }
    if (take.why || code !== lang || by !== speaker() || text !== T.sentences[i]) return false
    takes = { sample: take }; now = 'sample'; return true
  } catch { voices[code] = null; return false }
}
const files = {}
/** Loads a file once, and says how far it is when that takes a while. */
const grab = url => files[url] ||= (async () => {
  const r = await fetch(url), all = +r.headers.get('content-length'); if (!r.ok) throw new Error(url); if (!r.body || !(all > 3e6)) return r.arrayBuffer()
  const parts = [], from = r.body.getReader(); let n = 0; for (;;) { const { done, value } = await from.read(); if (done) return new Blob(parts).arrayBuffer(); parts.push(value); n += value.length; if (document.body.classList.contains('empty')) $('#verdict').innerHTML = T.wait(Math.min(100, Math.round(n / all * 100))) + '<small>&nbsp;</small>' }
})().catch(e => { delete files[url]; throw e })
let drew = 0; const tick = async () => { if (performance.now() - drew > 16) { await new Promise(r => setTimeout(r)); drew = performance.now() } }      // lets the page move while the voice is computed
/** Every other sentence is read by the app itself: as usual, louder, or slowly and clearly. */
async function speak(style = 'normal') {
  const want = text, by = speaker(), off = () => text !== want || by !== speaker() || takes.normal || live
  try {
    const { read } = await import(tongue === 'vi' ? './voice.js' : './english.js'), x = await read(want, style, { get: grab, tick, who: by }), take = off() ? { why: 'off' } : prepare(x, RATE); if (take.why) return false
    now = style === 'normal' ? 'sample' : style; takes = { ...takes, [now]: Object.assign(take, { app: true }) }; return true
  } catch { return false }
}
let reading = false
async function again(style) {
  if (reading) return; reading = true; halt(); session('playback'); audio(); note(T.learn); scrollTo({ top: 0, behavior: 'smooth' })
  const ok = (takes.sample.app || await speak()) && await speak(style); reading = false; note(ok ? '' : takes.normal ? '' : T.err.voice); if (ok) { letters(); show(); play('her') }
}
/** Who speaks: the figure in the room and the computer voice change together. */
function faces() {
  const box = $('#talker'); $('#you').classList.toggle('boy', speaker() === 'boy'); box.setAttribute('aria-label', T.talker)
  if (!box.firstChild) for (const k of ['girl', 'boy']) { const face = $('#you svg').cloneNode(true); face.setAttribute('viewBox', '7 3 58 58'); box.append(el('button', { type: 'button', className: k, onclick: () => swap(k) }, face, el('span'))) }
  for (const b of box.children) { b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', b.className === speaker()); b.lastChild.textContent = T[b.className] }
}
async function swap(to) {
  if (to === speaker() || live || reading) return; talker = to; store.set('talker', to); faces(); if (takes.normal) return     // your own voice stays your own
  session('playback'); audio(); await use(text); if (takes.sample && to === speaker()) play('you')
}
let calls = 0
async function use(sentence) {
  const call = ++calls; halt(); scrollTo(0, 0); text = sentence; tongue = T.sentences.includes(text) ? lang : language(text, lang); takes = {}; result = null; letters(); boxes.forEach(b => raise(b, 1)); const c = document.body.classList; const known = T.sentences.includes(text); c.add('empty'); c.toggle('loading', known); c.toggle('waiting', !known); $('#verdict').innerHTML = known ? T.verdict(20) + `<small>${T.sample}</small>` : T.learn + '<small>&nbsp;</small>'; stage()   // both keep the space, so that nothing jumps
  const ok = await sample() || await speak(); if (call !== calls) return; if (ok) { c.remove('empty', 'loading', 'waiting'); letters(); show() } else if (!takes[now]) { c.remove('loading', 'waiting'); $('#verdict').textContent = T.read; stage() }
}

function choices() {
  const box = $('.choices'); box.textContent = ''
  for (const [id, [name, sub]] of Object.entries(T.who)) { const b = el('button', { type: 'button', onclick: () => { who = id; store.set('who', id); halt(); choices(); show() } }, el('i'), el('b', {}, name), el('small', {}, sub)); b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', id === who); box.append(b) }
  const f = $('#own'), d = f.querySelector('div'); f.hidden = who !== 'own'; d.textContent = ''
  OWN_HZ.forEach((hz, i) => d.append(el('label', {}, `${hz} Hz`, el('input', { type: 'number', inputMode: 'numeric', min: 0, max: 90, value: own[i], oninput: e => { own[i] = Math.min(90, Math.max(0, +e.target.value || 0)); halt(); show() } }))))
}
function dress() {
  T = TEXT[lang]; document.documentElement.lang = lang; document.title = T.title; document.querySelectorAll('[data-t]').forEach(e => { e.textContent = T[e.dataset.t] }); document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === lang))
  $('#say span').textContent = T.say; faces(); choices(); spiral()
  const a = $('#about div'); a.textContent = ''; for (const [h, p] of T.about) a.append(el('h3', {}, h), el('p', {}, p)); a.append(el('h3', {}, T.sourcesT), el('ul', {}, ...SOURCES.map(([name, url]) => el('li', {}, el('a', { href: url, target: '_blank', rel: 'noopener' }, name)))))
  const day = new Date(); $('#calendar b').textContent = day.getDate(); $('#calendar span').textContent = lang === 'vi' ? 'Tháng ' + (day.getMonth() + 1) : day.toLocaleDateString('en', { month: 'short' })
}
document.querySelectorAll('[data-lang]').forEach(b => { b.onclick = () => { if (b.dataset.lang === lang) return; lang = b.dataset.lang; store.set('lang', lang); dress(); use(T.sentences[0]) } })
/** The sentences you type stay on this device, the newest first. */
const mine = list => { if (list) store.set('mine', JSON.stringify(list.slice(0, 60))); else try { return JSON.parse(store.get('mine')) || [] } catch { return [] } }
$('#change').onclick = () => {
  const d = $('#pick'), list = d.querySelector('.list'), input = $('#own-text'), row = (s, more) => el('div', {}, el('button', { type: 'button', onclick: () => { d.close('picked'); use(s) } }, s), more)
  const fill = () => {
    const own = mine(); list.textContent = ''
    if (own.length) list.append(el('h3', {}, T.mineT), ...own.map(s => { const x = el('button', { type: 'button', className: 'del', onclick: () => { mine(mine().filter(q => q !== s)); fill() } }, '×'); x.setAttribute('aria-label', `${T.del}: ${s}`); return row(s, x) }))
    list.append(el('h3', {}, T.readyT), ...T.sentences.map(s => row(s)))
  }
  fill(); input.value = ''; d.returnValue = ''; d.showModal(); d.scrollTop = 0; $('#pickNo').onclick = () => d.close('')
  d.onclose = () => { const typed = input.value.replace(/\s+/g, ' ').trim(), s = inWords(typed, language(typed, lang)); if (d.returnValue !== 'use' || !/\p{L}/u.test(s)) return; if (!T.sentences.includes(s)) mine([s, ...mine().filter(q => q !== s)]); use(s) }
}
let timer; addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => { fit(); show() }, 120) })
new ResizeObserver(([r]) => $('#room').style.setProperty('--h', r.contentRect.height / 100 + 'px')).observe($('#room'))   // one hundredth of the height of the room

if (store.get('who') in HEARING) who = store.get('who')
dress(); document.fonts.ready.then(fit); use(text)
