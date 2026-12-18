"""Stereo mixing stage ported from Motif-Autonomous-Mixing (MIT, vendored weights in motif_weights/).

Ported from the repo's docs/headers: ChannelStrip (HP + 3 proportional-Q peaking bands),
shaper curves + SHA-256-verified MLP tables (baked to a 4097-point LUT, +-1.5 bound, classical
fallback), saturation stage (drive -> oversample -> shape -> DC block -> decimate -> auto-gain ->
trim -> dry/wet), constant-power pan, K-weighted loudness and a 4x true-peak estimate.

Differences (honest): offline zero-phase windowed-sinc decimator instead of the Kaiser halfband
chain; auto-gain via a -6 dBFS probe tone; gated BS.1770 integrated loudness added next to the
ungated figures; no neural advisor / kick / role recognition (roles come from a fixed map)."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from .fx import reverb

WEIGHTS = Path(__file__).parent / "motif_weights"
KINDS = ("tape", "tube", "diode", "fuzz", "fold")
MAX_OUT = 1.5
TABLE_N = 4097


# ---------------- weights ----------------
def shaper_digest(m: dict) -> str:
    s = "".join(f"L:{L['type']}:{L['input']}:{L['output']}:{L['activation']};" for L in m["layers"])
    s += "".join(f"P:{k}={v:.9g};" for k, v in m["params"].items()) + "\n"
    h = hashlib.sha256(s.encode())
    for w in m["weights"]:
        h.update(struct.pack("<f", w))
    return h.hexdigest()


def _topology_ok(m: dict) -> bool:
    L = m["layers"]
    if not 1 <= len(L) <= 3 or L[0]["input"] != 1 or L[-1]["output"] != 1:
        return False
    for a, b in zip(L, L[1:], strict=False):
        if a["output"] != b["input"]:
            return False
    need = sum(x["output"] * x["input"] + x["output"] for x in L)
    return (all(x["type"] == "dense" and x["activation"] in ("tanh", "linear", "relu")
                and x["output"] <= 64 for x in L) and need == len(m["weights"]))


def classical(kind: str, x: float) -> float:
    if kind == "tape":
        return x / math.sqrt(1.0 + x * x)
    if kind == "tube":
        b = 0.3
        sech2 = 1.0 - math.tanh(b) ** 2
        return (math.tanh(x + b) - math.tanh(b)) / sech2
    if kind == "diode":
        return 1.0 - math.exp(-x) if x >= 0 else -(1.0 - math.exp(x))
    if kind == "fuzz":
        return math.tanh(2.0 * x) if x >= 0 else 0.8 * math.tanh(2.5 * x)
    if kind == "fold":
        return math.sin(x)
    raise ValueError(f"unknown shaper kind {kind}")


class ShaperTable:
    """Verified MLP baked to a LUT. `valid` False => caller uses the classical curve."""

    def __init__(self, manifest: dict | None = None) -> None:
        self.valid = False
        self.lut: list[float] = []
        self.range = 6.0
        self.name = ""
        if manifest is not None:
            self._build(manifest)

    def _build(self, m: dict) -> None:
        try:
            if shaper_digest(m) != m.get("sha256") or not _topology_ok(m):
                return
            rng = float(m["params"].get("input_range", 6.0))
            scale = float(m["params"].get("output_scale", 1.0))
            if not 0.5 < rng <= 32.0:
                return
            layers, w, pos, mats = m["layers"], m["weights"], 0, []
            for L in layers:
                o, i = L["output"], L["input"]
                W = [w[pos + r * i: pos + (r + 1) * i] for r in range(o)]
                pos += o * i
                b = w[pos: pos + o]
                pos += o
                mats.append((W, b, L["activation"]))
            lut = []
            for k in range(TABLE_N):
                x = -rng + 2.0 * rng * k / (TABLE_N - 1)
                v = [x / rng]
                for W, b, act in mats:
                    v = [sum(wi * vi for wi, vi in zip(row, v, strict=True)) + bi
                         for row, bi in zip(W, b, strict=True)]
                    if act == "tanh":
                        v = [math.tanh(t) for t in v]
                    elif act == "relu":
                        v = [max(0.0, t) for t in v]
                y = v[0] * scale
                if not math.isfinite(y) or abs(y) > MAX_OUT:
                    return
                lut.append(y)
            self.lut, self.range, self.name, self.valid = lut, rng, str(m.get("name", "")), True
        except (KeyError, TypeError, ValueError):
            self.valid = False

    def eval(self, x: float) -> float:
        r = self.range
        u = (max(-r, min(r, x)) / r + 1.0) * 0.5 * (TABLE_N - 1)
        i0 = min(int(u), TABLE_N - 2)
        f = u - i0
        return self.lut[i0] * (1.0 - f) + self.lut[i0 + 1] * f


_TABLES: dict[str, ShaperTable] = {}


def shaper_table(kind: str) -> ShaperTable:
    if kind not in _TABLES:
        p = WEIGHTS / f"shaper_{kind}.json"
        _TABLES[kind] = ShaperTable(json.loads(p.read_text())) if p.is_file() else ShaperTable()
    return _TABLES[kind]


# ---------------- role presets ----------------
@dataclass(frozen=True)
class Preset:
    role: str
    group: int
    pan: float
    gain_db: float
    hp_hz: float
    eq: tuple[tuple[float, float, float], ...]
    sat: bool
    kind: str
    drive_db: float
    mix: float
    trim_db: float
    oversample: int


def preset_digest(doc: dict) -> str:
    h = hashlib.sha256()
    for p in doc["presets"]:
        s = f"R:{p['role']}:{p['group']}:{p['pan']:.9g}:{p['gain_db']:.9g}:{p['hp_hz']:.9g}:"
        for f, g, q in p["eq"]:
            s += f"{f:.9g},{g:.9g},{q:.9g}:"
        sat = p["sat"]
        s += (f"S{1 if sat['enabled'] else 0}:{KINDS.index(sat['kind'])}:{sat['drive_db']:.9g}:"
              f"{sat['mix']:.9g}:{sat['trim_db']:.9g}:{sat['oversample']};")
        h.update(s.encode())
    return h.hexdigest()


def load_role_presets() -> dict[str, Preset]:
    doc = json.loads((WEIGHTS / "role_presets_v1.json").read_text())
    if preset_digest(doc) != doc.get("sha256"):
        raise ValueError("role preset digest mismatch; refusing to use unverified presets")
    out: dict[str, Preset] = {}
    for p in doc["presets"]:
        s = p["sat"]
        out[p["role"]] = Preset(p["role"], p["group"], p["pan"], p["gain_db"], p["hp_hz"],
                                tuple((f, g, q) for f, g, q in p["eq"]), bool(s["enabled"]),
                                s["kind"], s["drive_db"], s["mix"], s["trim_db"], s["oversample"])
    return out


# ---------------- filters ----------------
def _biquad(x: list[float], b: tuple[float, float, float], a: tuple[float, float]) -> list[float]:
    b0, b1, b2 = b
    a1, a2 = a
    z1 = z2 = 0.0
    out = []
    ap = out.append
    for v in x:
        o = b0 * v + z1
        z1 = b1 * v - a1 * o + z2
        z2 = b2 * v - a2 * o
        ap(o)
    return out


def highpass(x: list[float], hz: float, sr: int) -> list[float]:
    f = min(hz, 0.45 * sr)
    w0 = 2 * math.pi * f / sr
    cs, al = math.cos(w0), math.sin(w0) / (2.0 * 0.70710678)
    a0 = 1.0 + al
    b0 = (1.0 + cs) * 0.5 / a0
    return _biquad(x, (b0, -(1.0 + cs) / a0, b0), (-2.0 * cs / a0, (1.0 - al) / a0))


def peaking(x: list[float], freq: float, gain_db: float, q_scale: float, sr: int) -> list[float]:
    freq = max(20.0, min(20000.0, freq))
    gain_db = max(-24.0, min(24.0, gain_db))
    if abs(gain_db) < 0.01:
        return x
    prop_q = (0.5 + 0.15 * abs(gain_db)) * max(0.1, q_scale)
    A = 10 ** (gain_db * 0.025)
    w0 = 2 * math.pi * min(freq, 0.49 * sr) / sr
    sn, cs = math.sin(w0), math.cos(w0)
    al = sn / (2.0 * prop_q)
    a0 = 1.0 + al / A
    return _biquad(x, ((1.0 + al * A) / a0, -2.0 * cs / a0, (1.0 - al * A) / a0),
                   (-2.0 * cs / a0, (1.0 - al / A) / a0))


def channel_strip(x: list[float], p: Preset, sr: int) -> list[float]:
    if p.hp_hz >= 10.0:
        x = highpass(x, p.hp_hz, sr)
    for f, g, q in p.eq:
        x = peaking(x, f, g, q, sr)
    return x


# ---------------- saturation ----------------
def _decimator(F: int) -> tuple[list[float], int]:
    M = 4 * F
    fc = 0.45 / F
    h = []
    for k in range(2 * M + 1):
        d = k - M
        sinc = 2 * fc if d == 0 else math.sin(2 * math.pi * fc * d) / (math.pi * d)
        win = 0.42 + 0.5 * math.cos(math.pi * d / (M + 1)) + 0.08 * math.cos(2 * math.pi * d / (M + 1))
        h.append(sinc * win)
    s = sum(h)
    return [v / s for v in h], M


def saturate(x: list[float], sr: int, kind: str, drive_db: float, mix: float, trim_db: float,
             oversample: int = 4, use_neural: bool = True, auto_gain: bool = True) -> list[float]:
    table = shaper_table(kind) if use_neural else None
    shape = table.eval if table is not None and table.valid else (lambda v: classical(kind, v))
    drive = 10 ** (max(-12.0, min(48.0, drive_db)) * 0.05)
    trim = 10 ** (max(-24.0, min(12.0, trim_db)) * 0.05)
    F = oversample if oversample in (1, 2, 4) else 1
    comp = 1.0
    if auto_gain:  # RMS match at -6 dBFS (probe tone)
        probe = [0.5 * math.sin(2 * math.pi * k / 48.0) for k in range(480)]
        y = [shape(v * drive) for v in probe]
        my = sum(y) / len(y)
        ry = math.sqrt(sum((v - my) ** 2 for v in y) / len(y))
        ri = math.sqrt(sum(v * v for v in probe) / len(probe))
        comp = ri / ry if ry > 1e-9 else 1.0
    n = len(x)
    hi: list[float] = []
    for i in range(n):
        a = x[i] * drive
        b = (x[i + 1] if i + 1 < n else x[i]) * drive
        for k in range(F):
            hi.append(shape(a + (b - a) * k / F))
    R = 1.0 - 2 * math.pi * 5.0 / (sr * F)
    xm = ym = 0.0
    for j, v in enumerate(hi):
        o = v - xm + R * ym
        xm, ym = v, o
        hi[j] = o
    if F > 1:
        h, M = _decimator(F)
        m = len(hi)
        wet = []
        for i in range(n):
            c = i * F
            lo, up = max(0, c - M), min(m, c + M + 1)
            wet.append(sum(h[k - c + M] * hi[k] for k in range(lo, up)))
    else:
        wet = hi
    g = trim * comp
    out = []
    for d, w in zip(x, wet, strict=True):
        y = mix * w * g + (1.0 - mix) * d
        out.append(y if math.isfinite(y) else 0.0)
    return out


# ---------------- metering ----------------
def _k_filter(x: list[float], sr: int) -> list[float]:
    G, f0, Q = 3.999843853973347, 1681.974450955533, 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    s1 = _biquad(x, ((Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
                     (Vh - Vb * K / Q + K * K) / a0),
                 (2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0))
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    return _biquad(s1, (1.0, -2.0, 1.0), (2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0))


def _lufs(ms: float) -> float:
    return -0.691 + 10.0 * math.log10(max(ms, 1e-12))


def true_peak_db(x: list[float]) -> float:
    pk = max((abs(v) for v in x), default=0.0)
    if pk <= 0:
        return -120.0
    taps = 12
    coef = []
    for k in range(1, 4):
        pos = 5.0 + 0.25 * k
        row = []
        for j in range(taps):
            d = pos - j
            sinc = 1.0 if abs(d) < 1e-12 else math.sin(math.pi * d) / (math.pi * d)
            u = d / 6.5
            w = (0.42 + 0.5 * math.cos(math.pi * u) + 0.08 * math.cos(2 * math.pi * u)
                 if abs(u) <= 1.0 else 0.0)
            row.append(sinc * w)
        coef.append(row)
    best = pk
    thresh = 0.5 * pk
    for i in range(len(x) - taps):
        if max(abs(x[i + 5]), abs(x[i + 6])) < thresh:
            continue
        win = x[i:i + taps]
        for row in coef:
            v = abs(sum(c * s for c, s in zip(row, win, strict=True)))
            if v > best:
                best = v
    return 20.0 * math.log10(best)


def loudness(left: list[float], right: list[float], sr: int) -> dict[str, float]:
    kl, kr = _k_filter(left, sr), _k_filter(right, sr)
    sq = [a * a + b * b for a, b in zip(kl, kr, strict=True)]
    pre = [0.0]
    for v in sq:
        pre.append(pre[-1] + v)
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    ms = [(pre[s + blk] - pre[s]) / blk for s in range(0, len(sq) - blk + 1, hop)] or \
         [sum(sq) / max(1, len(sq))]
    st_n = int(3.0 * sr)
    short = (pre[-1] - pre[max(0, len(sq) - st_n)]) / min(st_n, len(sq)) if sq else 0.0
    gated = [m for m in ms if _lufs(m) > -70.0]
    integ = -70.0
    if gated:
        rel = _lufs(sum(gated) / len(gated)) - 10.0
        kept = [m for m in gated if _lufs(m) > rel]
        integ = _lufs(sum(kept) / len(kept)) if kept else -70.0
    both = left + right
    return {"integrated_lufs": round(integ, 2), "momentary_last_lufs": round(_lufs(ms[-1]), 2),
            "short_term_ungated_lufs": round(_lufs(short), 2),
            "sample_peak_db": round(20 * math.log10(max(max((abs(v) for v in both), default=0), 1e-9)), 2),
            "true_peak_db_est": round(true_peak_db(left if max(map(abs, left), default=0) >=
                                                   max(map(abs, right), default=0) else right), 2)}


# ---------------- mix ----------------
ROLE_MAP = {"pad": "keys", "bass": "bass", "pulse": "guitar", "lead": "vocal", "rap": "vocal",
            "kick": "kick", "808": "bass", "snare": "snare", "hats": "hihat", "piano": "keys",
            "guitar": "guitar"}
R_DELAYS = (31.3, 35.9, 42.7, 46.1)


def motif_mix(stems: dict[str, list[float]], sr: int, role_map: dict[str, str] | None = None,
              target_lufs: float = -16.0, tp_ceiling_db: float = -1.0, reverb_mix: float = 0.28,
              quality: str = "fast",
              vocal_style: str | None = None, cat: tuple[str, ...] = (),
              tempo: float = 90.0, frontline_tape: str = "motif",
              pans: dict[str, float] | None = None) -> tuple[list[float], list[float], dict[str, object]]:
    presets = load_role_presets()
    style = fl_style = None
    if vocal_style and vocal_style.startswith("frontline-"):
        from .frontline import get_preset
        fl_style = get_preset(vocal_style)  # raises KeyError for unknown ids
    elif vocal_style:
        from .voicechain import get_style
        style = get_style(vocal_style)  # raises KeyError for unknown ids
    rmap = {**ROLE_MAP, **(role_map or {})}
    n = max((len(x) for x in stems.values()), default=0)
    L, R = [0.0] * n, [0.0] * n
    rep: list[dict[str, object]] = []
    for name, x in stems.items():
        role = rmap.get(name)
        p = presets.get(role) if role else None
        if p is None:  # unknown role => no preset (Motif: unknown sounds get none); pan from the engine's table
            pan, gain = (pans or {}).get(name, 0.0), 1.0
            rep.append({"stem": name, "role": None, "pan": pan})
        elif fl_style is not None and role == "vocal":
            from .frontline import run_frontline
            xin, tape_rep = x, "off"
            if frontline_tape == "motif" and p.sat:  # character first: the Motif vocal tape stage
                os_f = min(p.oversample, 2) if quality == "fast" else p.oversample
                xin = saturate(x, sr, p.kind, p.drive_db, p.mix, p.trim_db, os_f)
                tape_rep = {"kind": p.kind, "drive_db": p.drive_db, "mix": round(p.mix, 3),
                            "neural_table": shaper_table(p.kind).valid}
            xl, xr, chain = run_frontline(xin, sr, fl_style["params"])
            g = 10 ** (p.gain_db / 20.0) * 0.70710678  # dual-mono centre, same level as a centred mono stem
            for i in range(len(xl)):
                L[i] += xl[i] * g
                R[i] += xr[i] * g
            rep.append({"stem": name, "role": role, "pan": 0.0, **chain, "tape_stage": tape_rep,
                        "chain": f"frontline:{fl_style['name']}"})
            continue
        elif style is not None and role == "vocal":
            from .voicechain import run_style
            x, chain = run_style(x, sr, style["params"])
            pan, gain = p.pan, 10 ** (p.gain_db / 20.0)  # placement still comes from the Motif preset
            rep.append({"stem": name, "role": role, "pan": p.pan,
                        "chain": f"secret-voice:{style['id']}", **chain})
        else:
            y = channel_strip(x, p, sr)
            neural = False
            if p.sat:
                os_f = min(p.oversample, 2) if quality == "fast" else p.oversample
                neural = shaper_table(p.kind).valid
                y = saturate(y, sr, p.kind, p.drive_db, p.mix, p.trim_db, os_f)
            x, pan, gain = y, p.pan, 10 ** (p.gain_db / 20.0)
            rep.append({"stem": name, "role": role, "pan": p.pan, "hp_hz": p.hp_hz,
                        "eq_bands": sum(1 for _, g, _ in p.eq if abs(g) >= 0.01),
                        "sat": p.kind if p.sat else None, "neural_table": neural})
        th = (max(-1.0, min(1.0, pan)) + 1.0) * 0.25 * math.pi
        gl, gr = math.cos(th) * gain, math.sin(th) * gain
        for i, v in enumerate(x):
            L[i] += v * gl
            R[i] += v * gr
    L = reverb(L, sr, mix=reverb_mix)
    R = reverb(R, sr, mix=reverb_mix, delays_ms=R_DELAYS)
    cat_report: dict[str, object] = {}
    if cat:
        from .cat_recipes import PRESERVES_FOLD_DOWN, apply_recipe, fold_down_error
        from .recipe_search import apply_chain, search_recipes
        chain = list(cat)
        if chain == ["auto"]:
            found = search_recipes(L, R, sr, tempo)
            chain = list(found["top"][0]["chain"])  # type: ignore[index]
            cat_report["search"] = found
            cat_report["note"] = ("a 'cycle' step replaces the mix's own side signal with a regenerated one; "
                                  "the mono fold-down is unchanged either way")
        l0, r0 = L, R
        if chain != ["identity"]:
            L, R = apply_chain(L, R, sr, chain, tempo)
        cat_report.update({"chain": chain, "fold_down_error": fold_down_error(l0, r0, L, R),
                           "all_preserve_fold_down": all(PRESERVES_FOLD_DOWN.get(c.split(":")[0], False)
                                                         for c in chain if c != "identity")})
    before = loudness(L, R, sr)
    g_db = target_lufs - before["integrated_lufs"] if before["integrated_lufs"] > -70 else 0.0
    limited = False
    tp_after = before["true_peak_db_est"] + g_db
    if tp_after > tp_ceiling_db:
        g_db -= tp_after - tp_ceiling_db
        limited = True
    g = 10 ** (g_db / 20.0)
    L, R = [v * g for v in L], [v * g for v in R]
    after = loudness(L, R, sr)
    return L, R, {"stems": rep, "loudness_before": before, "loudness_after": after,
                  "gain_db": round(g_db, 2), "true_peak_limited": limited,
                  "target_lufs": target_lufs, "tp_ceiling_db": tp_ceiling_db, "quality": quality,
                  "vocal_style": vocal_style, "cat": cat_report,
                  "shaper_tables_valid": {k: shaper_table(k).valid for k in KINDS}}
