// test.js: run with "node --test test.js" (Node 22 or newer). Nothing to install.
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { F, NORMAL, HEARING, NORMAL_LEVEL, RATE, sii, room, curve, atAge, analyse, reach, listen, cochlea, resample, mumble, coarseness, dice, place, pitchAt, pitch } from './ear.js'
import { spell, hear, time, inWords } from './letters.js'
import { TEXT, SAMPLES, SOURCES, guesses, language } from './words.js'
import { read as aloud, syllable } from './voice.js'

const near = (a, b, d, why) => assert.ok(Math.abs(a - b) <= d, `${why || ''} ${a} should be ${b} ± ${d}`), pow = d => 10 ** (d / 10), db = p => 10 * Math.log10(p)
const read = f => fs.readFileSync(new URL(f, import.meta.url), 'utf8')

test('the speech index gives the two official results for one-third octaves (sii.to, C program)', () => {
  const speech = [90, 5, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, -10, -10, -10, -10], noise = [10, -10, -10, 75, -10, -10, -10, -10, -10, -10, -10, -10, -10, -10, 10, 10, 10, 10], loss = [90, ...Array(17).fill(0)]
  assert.equal(sii(speech, noise, loss).toFixed(3), '0.445')
  assert.equal(sii(speech, noise, loss, [0, 0, 0, 0, 0, 0, 0, 0, 0, .1, .1, .1, .1, .1, .1, .1, .3, 0]).toFixed(3), '0.438')
})

// Standard speech at four strengths (ANSI S3.5-1997, table 3), one metre in front of the mouth
const VOICE = { normal: NORMAL, raised: [33.81, 33.92, 38.98, 38.57, 39.11, 40.15, 38.78, 36.37, 33.86, 31.89, 28.58, 25.32, 22.35, 20.15, 16.78, 11.47, 7.67, 5.07], shout: [30.77, 36.65, 42.5, 46.51, 47.4, 49.24, 51.21, 51.44, 51.31, 49.63, 47.65, 44.32, 40.8, 38.13, 34.41, 28.24, 23.45, 20.72] }
const index = (voice, scene, who) => { const r = room(scene); return sii(voice.map((e, b) => db(pow(e) * (r.direct[b] + r.early))), voice.map((e, b) => db(pow(e) * r.late + (scene.tv ? pow(NORMAL[b]) : 0))), F.map(f => curve(HEARING[who], f))) }

test('grandma understands exactly when the World Health Organization says she should (0.45 is the line the app uses)', () => {
  const average = who => [500, 1000, 2000, 4000].reduce((s, f) => s + curve(HEARING[who], f), 0) / 4
  assert.ok(average('age80') > 25 && average('age80') <= 40, 'slight'); assert.ok(average('moderate') > 40 && average('moderate') <= 60, 'moderate'); assert.ok(average('severe') > 60 && average('severe') <= 80, 'severe')
  assert.ok(index(VOICE.normal, { far: 1 }, 'age80') >= .45, 'slight loss: repeats words spoken in a normal voice at 1 m')
  assert.ok(index(VOICE.normal, { far: 1 }, 'moderate') < .45 && index(VOICE.raised, { far: 1 }, 'moderate') >= .45, 'moderate loss: needs a raised voice at 1 m')
  assert.ok(index(VOICE.raised, { far: 1 }, 'severe') < .45 && index(VOICE.shout, { far: .3 }, 'severe') >= .45, 'severe loss: needs a shout next to the ear')
})

test('coming closer can replace shouting, but not hearing aids', () => {
  const start = { far: 4, back: true, tv: true }, beside = { far: .3 }, better = (who, voice) => index(voice, beside, who) - index(VOICE.shout, start, who)
  assert.ok(better('age80', VOICE.normal) > .1, 'typical loss at 80: a normal voice beside her beats a shout through the room')
  assert.ok(Math.abs(better('moderate', VOICE.normal)) < .05 && better('moderate', VOICE.raised) > .1, 'moderate loss: as good as a shout, and better with a raised voice')
  assert.ok([index(VOICE.raised, beside, 'severe'), index(VOICE.shout, start, 'severe')].every(i => i < .45), 'severe loss: neither is enough')
})

test('hearing at 80 follows ISO 7029', () => { const a = atAge(80); near(curve(a, 1000), 23.5, .5); near(curve(a, 4000), 43.2, .5); assert.ok(atAge(18).every(([, l]) => l === 0)) })

/** A pretend sentence: hiss, buzz, hiss. */
function sis() {
  const x = new Float32Array(RATE), r = dice(5), v = mumble(1, 3); let a = 0, b = 0
  for (let i = 0; i < RATE; i++) { const t = i / RATE, n = r() - .5, h = n - 2 * a + b; b = a; a = n; x[i] = (t > .2 && t < .4 || t > .6 && t < .8 ? h * .05 : t >= .4 && t <= .6 ? .25 * (Math.sin(2 * Math.PI * 220 * t) + .8 * Math.sin(2 * Math.PI * 440 * t) + .3 * Math.sin(2 * Math.PI * 2200 * t) + .2 * Math.sin(2 * Math.PI * 2860 * t)) : 0) + n * 1e-4 }
  return x
}
test('letters are found where they are spoken', () => {
  const words = spell('sis', 'en'), { units } = time(words, hear(sis())); assert.deepEqual(units.map(u => u.text), ['s', 'i', 's'])
  near(units[0].from, .2, .04); near(units[1].from, .4, .04); near(units[2].from, .6, .04); near(units[2].to, .8, .05)
})

test('the map of the inner ear: hissing sounds near the entrance, vowels further in', () => {
  near(pitchAt(0), 20677, 1, 'entrance'); near(pitchAt(1), 19.8, .1, 'middle'); for (const f of [250, 1000, 8000]) near(pitchAt(place(f)), f, .01)
  const x = sis(), a = analyse(x), { units } = time(spell('sis', 'en'), hear(x)), [s, i] = units.map(u => place(pitch(a, NORMAL_LEVEL - a.level, u.from, u.to, u.faint ? .85 : .5))); assert.ok(s < .35 && i > .65, `${s} ${i}`)
})

test('S sinks before the vowel, and every step towards her helps', () => {
  const x = sis(), a = analyse(x), { units } = time(spell('sis', 'en'), hear(x)), gain = NORMAL_LEVEL - a.level, got = (scene, who = 'moderate') => { const r = reach(a, gain, scene, HEARING[who]); return units.map(u => r.share(u.from, u.to)) }, mean = v => v.reduce((s, q) => s + q, 0) / v.length
  const one = got({ far: 1 }); assert.ok(one[0] < one[1] && one[2] < one[1], 'consonants go first')
  const start = { far: 4, tv: true, back: true }; for (const better of [{ ...start, far: 1 }, { ...start, tv: false }, { ...start, back: false, far: 1 }]) assert.ok(mean(got(better)) >= mean(got(start)))
  assert.ok(mean(got({ far: .3 })) > mean(got({ far: 4 }))); assert.ok(mean(got({ far: 4 })) > mean(got({ next: true }))); assert.ok(got({ far: 1 }, 'young').every(q => q > .999), 'a healthy ear at one metre is the 100 % mark'); assert.ok(mean(got({ far: 1 }, 'severe')) < mean(got({ far: 1 }, 'age80')))
})

test('the simulated ear: healthy ears change nothing, faint tones vanish, loud tones stay loud', () => {
  const tone = (f, level) => Float64Array.from({ length: RATE / 2 }, (_, i) => Math.SQRT2 * 10 ** (level / 20) * Math.sin(2 * Math.PI * f * i / RATE)), rms = x => { let s = 0; const m = x.subarray(3000, 9000); for (const v of m) s += v * v; return 10 * Math.log10(s / m.length) }
  for (const f of [250, 500, 1000, 2000, 4000, 8000]) near(rms(cochlea(tone(f, 60), HEARING.young)), 60, 1.2, f + ' Hz')
  const flat = [[250, 50], [8000, 50]], at = (f, l) => rms(cochlea(tone(f, l), flat)); near(at(1000, 105), 105, 5, 'loud'); near(at(1000, 50), 0, 5, 'at her threshold'); assert.ok(at(1000, 60) < 25 && at(1000, 40) < -15)
  assert.ok(coarseness(HEARING.severe).wide > coarseness(HEARING.age80).wide)
})

test('listen() is repeatable and quieter for her than for you', () => {
  const x = sis(), gain = NORMAL_LEVEL - analyse(x).level, a = listen(x, gain, { far: 1, tv: true }, HEARING.moderate), b = listen(x, gain, { far: 1, tv: true }, HEARING.moderate); assert.deepEqual(a.slice(5000, 5010), b.slice(5000, 5010))
  assert.ok(analyse(listen(x, gain, { far: 1 }, HEARING.moderate)).level < analyse(listen(x, gain, { far: 1 }, HEARING.young)).level - 8); assert.ok(a.every(Number.isFinite))
})

test('changing the sample rate keeps a tone what it was', () => { for (const sr of [16000, 44100, 48000]) { const y = resample(Float32Array.from({ length: sr }, (_, i) => Math.sin(2 * Math.PI * 3000 * i / sr)), sr); let s = 0; for (let i = 5000; i < 15000; i++) s += Math.abs(y[i] - Math.sin(2 * Math.PI * 3000 * i / RATE)); near(s / 10000, 0, .01, sr) } })

test('spelling: Vietnamese and English letter groups', () => {
  const t = (s, l) => spell(s, l).map(w => w.units.map(u => u.text).join('-')).join(' ')
  assert.equal(t('Nghỉ ngơi, thuốc gì quả giống?', 'vi'), 'Ngh-ỉ ng-ơ-i th-u-ố-c g-ì qu-ả gi-ố-ng'); assert.equal(t('She knocks on the kitchen light', 'en'), 'Sh-e kn-o-ck-s o-n th-e k-i-tch-e-n l-igh-t')
  for (const l of ['en', 'vi']) for (const s of TEXT[l].sentences) assert.equal(spell(s, l).map(w => w.before + w.units.map(u => u.text).join('') + w.after).join(' '), s.normalize('NFC'))
})

test('guessing: what got through must agree, what was lost is open', () => {
  const ask = (word, lang, share) => { const w = spell(word, lang)[0]; return guesses(w, w.units.map(share), lang, true) }, noConsonants = u => u.faint || u.say.includes('_') ? .05 : .9
  assert.deepEqual(ask('sister', 'en', () => 1).words, []); const s = ask('pills', 'en', noConsonants); assert.ok(s.words.includes('hill') && s.words.includes('still') && !s.words.includes('ball')); assert.equal(s.count, s.words.length + 1)
  const c = ask('chưa', 'vi', noConsonants); assert.ok(c.words.includes('xưa') && c.words.includes('trưa') && !c.words.includes('chùa')); assert.ok(ask('bà', 'vi', () => .9).count < ask('bà', 'vi', () => .1).count)
  for (const [word, lang] of [['Hannah', 'en'], ['phở', 'vi']]) { assert.ok(ask(word, lang, () => .1).count > 50, 'names and rare words are compared by their sounds'); assert.equal(ask(word, lang, () => .9).words.includes(word.toLowerCase()), false) }
  assert.equal(ask('Hannah', 'en', () => .9).count, 1); assert.equal(ask('wifi', 'vi', () => .1).count, 0, 'not a Vietnamese syllable, so nothing is counted'); assert.equal(ask('wifi', 'vi', () => .9).count, 1)
})

test('a typed sentence may be in the other language', () => {
  for (const l of ['en', 'vi']) { for (const s of TEXT.en.sentences) assert.equal(language(s, l), 'en', s); for (const s of TEXT.vi.sentences) assert.equal(language(s, l), 'vi', s) }
  assert.equal(language('Con về lúc 6h30, bà ăn phở nha!', 'en'), 'vi'); assert.equal(language('Mẹ ơi!', 'en'), 'vi'); assert.equal(language('To hơn đi con', 'en'), 'vi'); assert.equal(language('Ba oi, an com chua?', 'vi'), 'vi'); assert.equal(language('Nana, the café is closed today.', 'vi'), 'en'); for (const l of ['en', 'vi']) assert.equal(language('Hannah baked rolls', l), 'en')
})

test('numbers are written the way people say them', () => {
  for (const [a, b] of [['Con về lúc 6h30', 'Con về lúc sáu giờ rưỡi'], ['Hết 500k rồi bà', 'Hết năm trăm nghìn rồi bà'], ['21 quả, 15 quả, 105 quả', 'Hai mươi mốt quả, mười lăm quả, một trăm lẻ năm quả'], ['uống 1/2 viên', 'uống nửa viên'], ['Ngày 30/12', 'Ngày ba mươi tháng mười hai'], ['1.250.000 đồng', 'Một triệu hai trăm năm mươi nghìn đồng']]) assert.equal(inWords(a, 'vi'), b)
  for (const [a, b] of [['See you at 7:15', 'See you at seven fifteen'], ['the 3rd, the 21st, the 30th', 'the third, the twenty first, the thirtieth'], ['5pm', 'Five pm'], ['101 dogs', 'One hundred and one dogs'], ['No numbers here.', 'No numbers here.']]) assert.equal(inWords(a, 'en'), b)
})

test('short forms are written out: units, money, chat language', () => {
  for (const [a, b] of [['Mua 5kg gạo', 'Mua năm cân gạo'], ['Trời 38°C', 'Trời ba mươi tám độ'], ['Hết 15.000đ', 'Hết mười lăm nghìn đồng'], ['Cháu ko ăn dc', 'Cháu không ăn được'], ['Ko, bà ơi,bà ăn đi', 'Không, bà ơi, bà ăn đi'], ['Vitamin K', 'Vitamin K']]) assert.equal(inWords(a, 'vi'), b)
  for (const [a, b] of [['It costs $5', 'It costs five dollars'], ['2kg & 30°C', 'Two kilos and thirty degrees']]) assert.equal(inWords(a, 'en'), b)
})

const file = async name => { const b = fs.readFileSync(new URL(name, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }
test('the Vietnamese voice knows the sounds of every syllable', () => {
  for (const [w, s] of Object.entries({ thuốc: 't <sac_nhap> uə -c', gì: 'z <huyen> i', giếng: 'z <sac> iɛ -ŋ', quyển: 'k w <hoi> iɛ -n', quốc: 'k <sac_nhap> uə -c', nghỉ: 'ŋ <hoi> i', khuya: 'x w <ngang> iə', yêu: '<ngang> iɛ -w', nói: 'n <sac> ɔ -j' })) assert.equal(syllable(w).join(' '), s, w)
  for (const w of read('words.js').match(/^const VI = '([^']+)'/m)[1].split(' ')) assert.ok(syllable(w), w); for (const w of ['street', 'Zoom', 'cac', 'bàà', 'gym']) assert.equal(syllable(w), null, w)
})
test('the voice reads any sentence, and louder or slower when asked', async () => {
  for (const s of ['Con mèo nó ngủ trên ghế của bà.', 'Bà ơi, cháu gửi ảnh qua Facebook rồi!', 'Khoai lang nướng thơm quá, bà ăn không?']) { const x = await aloud(s, 'normal', { get: file }), rate = s.split(' ').length / (x.length / RATE); assert.ok(x.every(Number.isFinite)); assert.ok(rate > 2.5 && rate < 7, `${rate} words a second`); assert.ok(time(spell(s, 'vi'), hear(x)).score > -1, s) }
  const [a, b, c] = await Promise.all(['normal', 'loud', 'clear'].map(style => aloud('Tối nay cả nhà ăn cơm lúc sáu giờ.', style, { get: file }))); near(analyse(b).level - analyse(a).level, 5, 1.5, 'dB louder'); assert.ok(c.length > 1.4 * a.length); await assert.rejects(aloud('?!', 'normal', { get: file }))
})

test('both languages say the same things', () => {
  const keys = (o, p = '') => Object.entries(o).flatMap(([k, v]) => v && typeof v === 'object' && !Array.isArray(v) ? keys(v, p + k + '.') : p + k).sort(); assert.deepEqual(keys(TEXT.en), keys(TEXT.vi))
  for (const l of ['en', 'vi']) { assert.equal(TEXT[l].about.length, TEXT.en.about.length); for (const who of ['girl', 'boy']) { assert.equal(SAMPLES[l][who].length, TEXT[l].sentences.length); for (const [a, b] of SAMPLES[l][who]) assert.ok(b - a > 1 && b - a < 6) } for (const s of TEXT[l].sentences) for (const w of spell(s, l)) assert.ok(guesses(w, w.units.map(() => 0), l, true).count > 1, w.word) }
  assert.ok(SOURCES.every(([n, u]) => n && /^https:\/\//.test(u)))
  const used = [...read('index.html').matchAll(/data-t="(\w+)"/g)].map(m => m[1]); for (const k of used) assert.ok(k in TEXT.en, k)
})

test('your voice stays on your device', () => {
  const html = read('index.html'), files = ['app.js', 'ear.js', 'letters.js', 'words.js', 'mic.js', 'voice.js', 'english.js'], all = re => files.flatMap(f => [...read(f).matchAll(re)].map(m => m[1])); assert.match(html, /default-src 'none'/); assert.match(html, /connect-src 'self'/); assert.doesNotMatch(html, /<script(?![^>]*src="app\.js")/)
  assert.deepEqual(all(/\bfetch\(([^)]*)\)/g), ['`sample-${code}.mp3`', 'url'], 'only the sample voices and what the two readers ask for:'); assert.deepEqual(all(/(?<![\w.])get\(['"]([^'"]*)['"]\)/g), ['voice.bin', 'tiny-voca-js.gguf'])
  for (const f of files) assert.doesNotMatch(read(f), /XMLHttpRequest|sendBeacon|WebSocket|MediaRecorder|indexedDB/, f)
})
