"""train.py: makes weights.js, the small network that tells letters.js which sound is heard in every 10 ms.

No real person was recorded. The voices are synthetic: Piper with 904 LibriTTS-R speakers (English) and the VAIS-1000 voice
(Vietnamese), both CC BY 4.0, and espeak-ng. Because the computer speaks, it also knows when every sound starts and ends.

  pip install torch numpy scipy onnx onnxruntime espeakng-loader wordfreq
  # voices: https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models, unpacked next to this file:
  #   vits-piper-en_US-libritts_r-medium, vits-piper-vi_VN-vais1000-medium
  python3 train.py speak en 6400 && python3 train.py speak vi 2300 && python3 train.py speak espeak 900
  python3 train.py learn            # about 15 minutes on two processor cores, writes weights.js
"""
import base64, ctypes, glob, json, math, os, pickle, re, struct, sys, unicodedata
import numpy as np

# ─── the ear: 28 bands from 100 to 7600 Hz, every 10 ms (the same sums as in letters.js)
RATE, HOP, WIN, NFFT, NB = 24000, 240, 480, 1024, 28
erb = lambda f: 21.4 * np.log10(4.37e-3 * f + 1)
centre = np.linspace(erb(100), erb(7600), NB); W = np.maximum(0, 1 - np.abs(erb(np.arange(NFFT // 2 + 1) * RATE / NFFT)[None] - centre[:, None]) / (centre[1] - centre[0])); W /= W.sum(1, keepdims=True)
HANN = .5 - .5 * np.cos(2 * np.pi * (np.arange(WIN) + .5) / WIN)
def bands(x, sr):
    from scipy.signal import resample_poly
    g = math.gcd(sr, RATE); x = resample_poly(np.asarray(x, np.float64), RATE // g, sr // g); n = max(1, math.ceil(len(x) / HOP)); p = np.concatenate([np.zeros(WIN), x, np.zeros(2 * WIN)])
    i = np.arange(n)[:, None] * HOP + HOP // 2 + WIN // 2 + np.arange(WIN)[None]; return (np.abs(np.fft.rfft(p[i] * HANN, NFFT)) ** 2 @ W.T).astype(np.float32)
def norm(P):
    tot = P.sum(1); ref = np.sort(tot)[int(.95 * (len(tot) - 1))]; L = 10 * np.log10(P + ref / NB * 1e-6 + 1e-30); return np.clip((L - L[tot > ref * 10 ** -3.5].mean(0)) / 12, -4, 3).astype(np.float32)

# ─── the 27 sounds, and which signs of the phonetic alphabet belong to them
CL = '_iea@oumnNlrwjbdgptkfsSvzhx'; IX = {c: i for i, c in enumerate(CL)}
MAP = {ch: c for c, s in {'i': 'iɪᵻ', 'e': 'eɛ', 'a': 'aæɑʌɐ', '@': 'əɜɚy', 'o': 'ɔoɒ', 'u': 'uʊ', 'm': 'm', 'n': 'nɲ', 'N': 'ŋ', 'l': 'l', 'r': 'ɹr', 'w': 'w', 'j': 'j', 'b': 'b', 'd': 'dɗɾ', 'g': 'ɡɣg', 'p': 'p', 't': 't', 'k': 'kc', 'f': 'fθ', 's': 's', 'S': 'ʃ', 'v': 'vð', 'z': 'zʒʐ', 'h': 'h', 'x': 'x', '_': 'ʔ'}.items() for ch in s}
def pieces(sign, vi): return [MAP[c] for c in sign if c in MAP and not (vi and c == 'ɜ')]          # ɜ is a tone in the Vietnamese voices

# ─── speaking
class Id(ctypes.Union): _fields_ = [('number', ctypes.c_int), ('name', ctypes.c_char_p), ('string', ctypes.c_char * 8)]
class Event(ctypes.Structure): _fields_ = [('type', ctypes.c_int), ('uid', ctypes.c_uint), ('text', ctypes.c_int), ('length', ctypes.c_int), ('ms', ctypes.c_int), ('sample', ctypes.c_int), ('user', ctypes.c_void_p), ('id', Id)]
class Espeak:
    def __init__(s):
        import espeakng_loader as L
        s.lib = ctypes.CDLL(L.get_library_path()); s.sr = s.lib.espeak_Initialize(2, 0, os.fsencode(L.get_data_path()), 3); s.wav, s.ev = [], []
        s.lib.espeak_TextToPhonemes.restype = ctypes.c_char_p; s.lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        def got(w, n, e):
            if n > 0: s.wav.append(np.ctypeslib.as_array(w, (n,)).copy())
            i = 0
            while e[i].type != 0:
                if e[i].type == 7: s.ev.append((e[i].sample / s.sr, e[i].id.string.decode('utf8', 'ignore')))
                i += 1
            return 0
        s.cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.POINTER(Event))(got); s.lib.espeak_SetSynthCallback(s.cb)
    def ipa(s, text, voice):
        s.lib.espeak_SetVoiceByName(voice.encode()); out = ''
        for part, mark in re.findall(r'([^,.;:?!]+)([,.;:?!]*)', text):
            if part.strip():
                p = ctypes.c_char_p(part.strip().encode()); q = ''
                while p.value: q += ' ' + s.lib.espeak_TextToPhonemes(ctypes.byref(p), 1, 2).decode()
                out += (' ' if out else '') + re.sub(r'\([a-z-]+\)', '', q).strip() + mark[:1]
        return unicodedata.normalize('NFD', out)
    def say(s, text, voice, rate, pitch, rng):
        s.wav.clear(); s.ev.clear(); s.lib.espeak_SetVoiceByName(voice.encode()); [s.lib.espeak_SetParameter(k, int(v), 0) for k, v in ((1, rate), (3, pitch), (4, rng))]; t = text.encode() + b'\0'
        s.lib.espeak_Synth(t, len(t), 0, 1, 0, 0x101, None, None); s.lib.espeak_Synchronize(); y = np.concatenate(s.wav) / 32768; e = s.ev
        return y, [(n or '_', a, e[k + 1][0] if k + 1 < len(e) else len(y) / s.sr) for k, (a, n) in enumerate(e)]
class Piper:
    """A Piper voice that also hands out how long it held every sound."""
    def __init__(s, folder, es):
        import onnx, onnxruntime as ort
        f = glob.glob(folder + '/*.onnx.json')[0]; s.c = json.load(open(f)); m = onnx.load(f[:-5]); w = next(n for n in m.graph.node if n.op_type == 'Ceil').output[0]; m.graph.output.append(onnx.helper.make_tensor_value_info(w, onnx.TensorProto.FLOAT, None))
        s.run = ort.InferenceSession(m.SerializeToString()); s.sr, s.n, s.es = s.c['audio']['sample_rate'], s.c['num_speakers'], es
    def say(s, text, who, slow, noise, wobble):
        m = s.c['phoneme_id_map']; sign = ['^'] + [c for c in s.es.ipa(text, s.c['espeak']['voice']) if c in m] + ['$']; ids = [i for c in sign[:-1] for i in (m[c][0], 0)] + [m['$'][0]]
        feed = {'input': np.array([ids]), 'input_lengths': np.array([len(ids)]), 'scales': np.array([noise, slow, wobble], np.float32), **({'sid': np.array([who])} if s.n > 1 else {})}
        y, w = s.run.run(None, feed); edge = np.concatenate([[0], np.cumsum(w.reshape(-1))]) * 256 / s.sr; half = lambda i: (edge[i] + edge[i + 1]) / 2
        return y.reshape(-1), [(c, 0 if k == 0 else half(2 * k - 1), edge[-1] if k == len(sign) - 1 else half(2 * k + 1)) for k, c in enumerate(sign)]
def speak(kind, count):
    from wordfreq import top_n_list
    R = np.random.default_rng(len(kind)); es = Espeak(); word = {l: [w for w in top_n_list(l, 4000) if re.fullmatch("[a-zà-ỹđ']+", w)] for l in ('en', 'vi')}; out = []; v = kind != 'espeak' and Piper(glob.glob(f"vits-piper-{dict(en='en_US-libritts_r', vi='vi_VN-vais1000')[kind]}*/")[0], es)
    for i in range(count):
        lang = kind if v else 'vi' if R.random() < .8 else 'en'; text = ' '.join(w + (',' if R.random() < .12 else '') for w in R.choice(word[lang], R.integers(3, 11))).strip(',') + str(R.choice(['.', '?']))
        if v: y, seg = v.say(text, int(R.integers(v.n)), R.uniform(.8, 1.8), R.uniform(.3, .9), R.uniform(.3, 1)); sr = v.sr
        else: y, seg = es.say(text, ('vi' if lang == 'vi' else 'en-us') + '+' + str(R.choice(['m1', 'm3', 'm5', 'm7', 'f1', 'f2', 'f4', 'f5', 'klatt', 'klatt3'])), R.uniform(100, 230), R.uniform(15, 90), R.uniform(20, 90)); sr = es.sr
        out.append((kind, lang, seg, bands(y, sr))); i % 200 or print(i, flush=True)
    pickle.dump(out, open(f'spoken_{kind}.pkl', 'wb'))

# ─── learning
def first(kind, lang, seg, T):
    """What we know at the start: a sound for every 10 ms, or -1 for "not sure" (Piper hides parts of sounds in its spaces and stress marks)."""
    y = np.full(T, -1)
    for c, a, b in seg:
        i, j, p = round(a * 100), round(b * 100), pieces(c, lang == 'vi')
        if c in '_^$.,?!': y[i:j] = 0
        else:
            for k, q in enumerate(p): y[i + (j - i) * k // len(p): i + (j - i) * (k + 1) // len(p)] = IX[q]
    return y
def align(logp, order):
    """The best way to lay the known order of sounds along the recording. 0 is a pause and may be skipped, every other sound lasts at least 20 ms."""
    S = [(c, k) for c in order for k in range(1 if c == 0 else 2)]; n = len(S); c = np.array([q[0] for q in S]); hold = np.array([q[0] == 0 or q[1] == 1 for q in S]); jump = np.array([q > 1 and S[q][1] == 0 and c[q - 1] == 0 for q in range(n)]); D = np.full(n, -1e9); D[:2] = logp[0, c[:2]]; back = np.zeros((len(logp), n), np.int8)
    for t in range(1, len(logp)):
        M = np.stack([np.where(hold, D, -1e9), np.concatenate([[-1e9], D[:-1]]), np.where(jump, np.concatenate([[-1e9] * 2, D[:-2]]), -1e9)]); back[t] = a = M.argmax(0); D = M[a, np.arange(n)] + logp[t, c]
    q = n - 1 if D[-1] >= D[-2] else n - 2; y = np.empty(len(logp), int)
    for t in range(len(logp) - 1, -1, -1): y[t] = c[q]; q -= int(back[t, q])
    return y
def disturb(P, y, R):
    """Other voices, rooms, microphones and moods."""
    P = P.copy()
    if R.random() < .6: i = np.arange(0, len(P) - 1, R.uniform(.7, 1.5)).astype(int); P, y = P[i], y[i]                                    # tempo
    if R.random() < .7: g = np.clip(np.arange(NB) + R.uniform(-1.6, 1.6) * np.linspace(.3, 1, NB), 0, NB - 1); a = g.astype(int); b = np.minimum(a + 1, NB - 1); L = np.log(P + 1e-12); P = np.exp(L[:, a] * (1 - g + a) + L[:, b] * (g - a))   # size of the speaker
    if R.random() < .6: P[np.isin(y, [IX[c] for c in 'ptkfsSvzhx'])] *= 10 ** R.uniform(-1, .8)                                            # shouted or careful: consonants weaker or stronger
    if R.random() < .5: P = P * 10 ** (np.interp(np.arange(NB), np.linspace(0, NB - 1, 5), R.normal(0, 5, 5)) / 10)                         # microphone
    if R.random() < .5:                                                                                                                      # echo
        a = 10 ** (-6 / (R.uniform(.12, .8) * 100)); g = 10 ** R.uniform(-1.8, -.3) * (1 - a); e = 0
        for t in range(len(P)): old = P[t].copy(); P[t] += e; e = e * a + old * g
    ref = np.sort(P.sum(1))[int(.95 * (len(P) - 1))]; tilt = 10 ** (-np.linspace(0, R.uniform(-4, 22), NB) / 10); return (P + ref * 10 ** (-R.uniform(4, 50) / 10) * tilt / tilt.sum() * R.gamma(3., 1 / 3, P.shape)).astype(np.float32), y
def learn():
    import torch, torch.nn as nn, torch.nn.functional as Fn
    class Net(nn.Module):
        def __init__(s, w=72):
            super().__init__(); s.a = nn.Conv1d(NB, w, 5, padding=2); s.r = nn.ModuleList(nn.Conv1d(w, w, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)); s.n = nn.ModuleList(nn.BatchNorm1d(w) for _ in range(5)); s.o = nn.Conv1d(w, len(CL), 1)
        def forward(s, x):
            h = Fn.relu(s.n[0](s.a(x)))
            for c, n in zip(s.r, s.n[1:]): h = h + Fn.relu(n(c(h)))
            return s.o(h)
    torch.manual_seed(1); R = np.random.default_rng(5); D = [d for f in sorted(glob.glob('spoken_*.pkl')) for d in pickle.load(open(f, 'rb'))]; Y = [first(k, l, s, len(P)) for k, l, s, P in D]; m = Net(); say = lambda P: Fn.log_softmax(m(torch.tensor(norm(P)).T[None])[0].T, 1).detach().numpy(); frames = sum(len(d[3]) for d in D)
    for stage, epochs in enumerate((3, 3, int(os.environ.get('EPOCHS', 12)))):
        if stage:                                                                                                                            # improve the labels with what was learned so far
            m.eval()
            for i, (kind, lang, seg, P) in enumerate(D):
                if kind == 'espeak': continue
                order = [0]
                for c, _, _ in seg: order += [IX[q] for q in pieces(c, lang == 'vi')] or ([0] if c in '^$.,?! ' and order[-1] else [])
                Y[i] = align(say(P), order)
        opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4); total = max(1, epochs * frames / 192 / 48); plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: max(.03, .5 + .5 * math.cos(math.pi * min(1, k / total)))); weight = torch.ones(len(CL)); weight[0] = .6; m.train()
        for e in range(epochs):
            X, Z, right, all_ = [], [], 0, 0
            for i in R.permutation(len(D)):
                P, y = disturb(D[i][3], Y[i], R); x = norm(P)
                for s in range(0, max(1, len(x) - 40), 192):
                    a, b = x[s:s + 192], y[s:s + 192]; X.append(np.pad(a, ((0, 192 - len(a)), (0, 0)))); Z.append(np.pad(b, (0, 192 - len(b)), constant_values=-1))
                    if len(X) == 48: o, z = m(torch.tensor(np.stack(X)).transpose(1, 2)), torch.tensor(np.stack(Z)); opt.zero_grad(); Fn.cross_entropy(o, z, weight, ignore_index=-1).backward(); opt.step(); plan.step(); k = z >= 0; right += int((o.argmax(1)[k] == z[k]).sum()); all_ += int(k.sum()); X, Z = [], []
            print(f'stage {stage} epoch {e}: {100 * right / max(1, all_):.1f} % of the moments right', flush=True)
    m.eval(); prior = np.mean([np.exp(say(d[3])).mean(0) for d in D[::7]], 0); m.o.bias.data -= .3 * torch.tensor(np.log(prior), dtype=torch.float32); out = bytes([6])                       # rare sounds get a fair chance
    for c, n in [(m.a, m.n[0]), *zip(m.r, m.n[1:]), (m.o, None)]:
        w, b = c.weight.detach().numpy().astype(float), c.bias.detach().numpy().astype(float)
        if n is not None: g = (n.weight / torch.sqrt(n.running_var + n.eps)).detach().numpy(); b = (b - n.running_mean.numpy()) * g + n.bias.detach().numpy(); w = w * g[:, None, None]
        out += bytes([w.shape[1], w.shape[0], w.shape[2], c.dilation[0]])
        for k in range(len(w)): s = max(np.abs(w[k]).max(), 1e-9) / 127; out += struct.pack('<ff', s, b[k]) + np.round(w[k] / s).astype(np.int8).tobytes()
    open('weights.js', 'w').write("// weights.js: the 75 000 numbers inside the small network of letters.js, made by train.py from synthetic voices.\nexport const WEIGHTS = '" + base64.b64encode(out).decode() + "'\n"); print(len(out), 'bytes')

if __name__ == '__main__':
    if sys.argv[1:2] == ['speak']: speak(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] == ['learn']: learn()
    else: print(__doc__)
