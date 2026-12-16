"""Secret Voice vocal strip: Python port of ljrseals-dev/secret-voice (MIT) DSP, plus its style catalog.

Chain order (as in PluginProcessor.cpp): input trim -> high-pass -> [formant shifter: NOT ported, every
preset leaves it bypassed] -> 4-band EQ -> 4-band multiband compressor -> de-esser -> tape/tube saturation
-> noise bed -> output fader -> limiter -> ProDither.

Mono port: the plugin's detectors are stereo-linked, so identical channels behave exactly like one channel.
Differences: parameter smoothing is omitted (static styles), float64 instead of float32, limiter latency is
compensated by trimming, stereo width is ignored."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

CATALOG = Path(__file__).parent / "secret_voice" / "styles_v1.json"
TWO_PI = 2.0 * math.pi


# ---------------- catalog ----------------
def _digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_catalog() -> dict:
    doc = json.loads(CATALOG.read_text())
    if _digest(doc) != doc.get("sha256"):
        raise ValueError("secret-voice style catalog digest mismatch; refusing to load")
    return doc


def style_ids() -> list[str]:
    return [s["id"] for s in load_catalog()["styles"]]


def get_style(style_id: str) -> dict:
    doc = load_catalog()
    for s in doc["styles"]:
        if s["id"] == style_id:
            return {**s, "params": {**doc["defaults"], **s["values"]}}
    raise KeyError(f"unknown style {style_id!r}; choose from {style_ids()}")


# ---------------- RBJ biquads (Biquad.h) ----------------
def _trig(sr: float, f: float, q: float) -> tuple[float, float]:
    f = min(max(f, 1.0), sr * 0.49)
    q = max(q, 0.05)
    w0 = TWO_PI * f / sr
    return math.cos(w0), math.sin(w0) / (2.0 * q)


def _norm(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> tuple[float, ...]:
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def lowpass(sr: float, f: float, q: float):
    cw, al = _trig(sr, f, q)
    return _norm((1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + al, -2 * cw, 1 - al)


def highpass(sr: float, f: float, q: float):
    cw, al = _trig(sr, f, q)
    return _norm((1 + cw) / 2, -(1 + cw), (1 + cw) / 2, 1 + al, -2 * cw, 1 - al)


def bandpass(sr: float, f: float, q: float):
    cw, al = _trig(sr, f, q)
    return _norm(al, 0.0, -al, 1 + al, -2 * cw, 1 - al)


def allpass(sr: float, f: float, q: float):
    cw, al = _trig(sr, f, q)
    return _norm(1 - al, -2 * cw, 1 + al, 1 + al, -2 * cw, 1 - al)


def peak(sr: float, f: float, q: float, g_db: float):
    cw, al = _trig(sr, f, q)
    A = 10 ** (g_db / 40.0)
    return _norm(1 + al * A, -2 * cw, 1 - al * A, 1 + al / A, -2 * cw, 1 - al / A)


def lowshelf(sr: float, f: float, q: float, g_db: float):
    cw, al = _trig(sr, f, q)
    A = 10 ** (g_db / 40.0)
    be = 2.0 * math.sqrt(A) * al
    return _norm(A * ((A + 1) - (A - 1) * cw + be), 2 * A * ((A - 1) - (A + 1) * cw),
                 A * ((A + 1) - (A - 1) * cw - be), (A + 1) + (A - 1) * cw + be,
                 -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - be)


def highshelf(sr: float, f: float, q: float, g_db: float):
    cw, al = _trig(sr, f, q)
    A = 10 ** (g_db / 40.0)
    be = 2.0 * math.sqrt(A) * al
    return _norm(A * ((A + 1) + (A - 1) * cw + be), -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - be), (A + 1) - (A - 1) * cw + be,
                 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - be)


class Bq:
    """Transposed direct-form II, one channel."""
    __slots__ = ("b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, c: tuple[float, ...]) -> None:
        self.b0, self.b1, self.b2, self.a1, self.a2 = c
        self.z1 = self.z2 = 0.0

    def p(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


def run(x: list[float], c: tuple[float, ...]) -> list[float]:
    b = Bq(c)
    return [b.p(v) for v in x]


class LR4:
    """Linkwitz-Riley 4th order split (Crossover.h)."""

    def __init__(self, sr: float, f: float) -> None:
        lp, hp = lowpass(sr, f, 0.70710678), highpass(sr, f, 0.70710678)
        self.l1, self.l2, self.h1, self.h2 = Bq(lp), Bq(lp), Bq(hp), Bq(hp)

    def split(self, x: float) -> tuple[float, float]:
        return self.l2.p(self.l1.p(x)), self.h2.p(self.h1.p(x))

    def allpass(self, x: float) -> float:
        lo, hi = self.split(x)
        return lo + hi


def _db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-6))


# ---------------- modules ----------------
def input_trim(x: list[float], sr: float, gain_db: float, xfmr: bool) -> list[float]:
    g = 10 ** (max(-24.0, min(24.0, gain_db)) / 20.0)
    if not xfmr:
        return [v * g for v in x]
    lf, ap = Bq(lowpass(sr, 120.0, 0.7071)), Bq(allpass(sr, 14000.0, 0.6))
    out = []
    for v in x:
        s = v * g
        l = lf.p(s)
        y = s + (0.5 * math.tanh(2.0 * l) - l)
        out.append(ap.p(y))
    return out


def eq4(x: list[float], sr: float, P: dict) -> list[float]:
    classic = round(P["eq_type"]) == 0
    sq = 0.55 if classic else 0.7071

    def pq(q: float, g: float) -> float:
        return q * (0.75 + 0.6 * abs(g) / 15.0) if classic else q

    bands = []
    if abs(P["eq_ls_g"]) > 1e-9:
        bands.append(lowshelf(sr, P["eq_ls_f"], sq, P["eq_ls_g"]))
    if abs(P["eq_lm_g"]) > 1e-9:
        bands.append(peak(sr, P["eq_lm_f"], pq(P["eq_lm_q"], P["eq_lm_g"]), P["eq_lm_g"]))
    if abs(P["eq_hm_g"]) > 1e-9:
        bands.append(peak(sr, P["eq_hm_f"], pq(P["eq_hm_q"], P["eq_hm_g"]), P["eq_hm_g"]))
    if abs(P["eq_hs_g"]) > 1e-9:
        bands.append(highshelf(sr, P["eq_hs_f"], sq, P["eq_hs_g"]))
    for c in bands:
        x = run(x, c)
    return x


def multiband(x: list[float], sr: float, P: dict) -> list[float]:
    xo1k, ap4k, ap200 = LR4(sr, 1000.0), LR4(sr, 4000.0), LR4(sr, 200.0)
    xo200, xo4k = LR4(sr, 200.0), LR4(sr, 4000.0)
    hp = highpass(sr, P["mb_sc_hpf"], 0.7071)
    peak_ms = (12.0, 8.0, 4.0, 2.0)
    st = []
    for b in range(4):
        k = f"mb_b{b + 1}_"
        st.append({"thr": P[k + "thr"], "ratio": max(1.0, P[k + "ratio"]), "mk": P[k + "mkup"],
                   "att": math.exp(-1.0 / (0.001 * P[k + "att"] * sr)),
                   "rel": math.exp(-1.0 / (0.001 * P[k + "rel"] * sr)),
                   "pd": math.exp(-1.0 / (0.001 * peak_ms[b] * sr)), "sc": Bq(hp), "pk": 0.0, "gr": 0.0})
    knee = 6.0
    out = []
    for v in x:
        lo, hi = xo1k.split(v)
        lo = ap4k.allpass(lo)
        hi = ap200.allpass(hi)
        b0, b1 = xo200.split(lo)
        b2, b3 = xo4k.split(hi)
        total = 0.0
        for s, sig in zip(st, (b0, b1, b2, b3), strict=True):
            d = s["sc"].p(sig)
            lvl = abs(d)
            s["pk"] = max(lvl, s["pk"] * s["pd"])
            ldb = _db(s["pk"]) if s["pk"] > 1e-6 else -120.0
            over = ldb - s["thr"]
            R = s["ratio"]
            if 2.0 * over > knee:
                odb = s["thr"] + over / R
            elif 2.0 * over >= -knee:
                xx = over + knee * 0.5
                odb = ldb + (1.0 / R - 1.0) * xx * xx / (2.0 * knee)
            else:
                odb = ldb
            tgt = odb - ldb
            c = s["att"] if tgt < s["gr"] else s["rel"]
            s["gr"] = c * s["gr"] + (1.0 - c) * tgt
            total += sig * 10 ** ((s["gr"] + s["mk"]) / 20.0)
        out.append(total)
    return out


def deess(x: list[float], sr: float, P: dict) -> list[float]:
    f, T, R = P["ds_freq"], P["ds_thr"], max(1.0, P["ds_ratio"])
    M = max(0.0, min(1.0, P["ds_mix"] / 100.0))
    det = Bq(bandpass(sr, f, 1.4))
    xo = LR4(sr, min(max(f * 0.7, 1500.0), sr * 0.4))
    att, rel = math.exp(-1.0 / (0.0003 * sr)), math.exp(-1.0 / (0.025 * sr))
    pdk = math.exp(-1.0 / (0.002 * sr))
    pk = gr = 0.0
    out = []
    for v in x:
        pk = max(abs(det.p(v)), pk * pdk)
        over = (_db(pk) if pk > 1e-6 else -120.0) - T
        tgt = -over * (1.0 - 1.0 / R) if over > 0.0 else 0.0
        c = att if tgt < gr else rel
        gr = c * gr + (1.0 - c) * tgt
        g = 10 ** (gr * M / 20.0)
        lo, hi = xo.split(v)
        out.append(lo + hi * g)
    return out


def _logcosh(x: float) -> float:
    x = abs(x)
    return x + math.log1p(math.exp(-2.0 * x)) - 0.6931471805599453


def saturate_sv(x: list[float], sr: float, mode: int, drive_pct: float, mix_pct: float) -> list[float]:
    g = 0.25 * 32.0 ** (max(0.0, min(100.0, drive_pct)) / 100.0)
    m = max(0.0, min(1.0, mix_pct / 100.0))
    bias = 0.35 if mode == 1 else 0.0
    tb = math.tanh(bias)
    dcR = 1.0 - TWO_PI * 8.0 / sr
    hp = Bq(highpass(sr, 20.0, 0.7071))
    prev = dcx = dcy = 0.0
    out = []
    for dry in x:
        u = g * dry + bias
        du = u - prev
        y = math.tanh(0.5 * (u + prev)) if abs(du) < 1e-6 else (_logcosh(u) - _logcosh(prev)) / du
        prev = u
        wet = (y - tb) / g
        dc = wet - dcx + dcR * dcy
        dcx, dcy = wet, dc
        o = hp.p(dc)
        out.append(dry + m * (o - dry))
    return out


class _NoiseGen:
    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFF
        self.p0 = self.p1 = self.p2 = self.brown = 0.0

    def nxt(self) -> tuple[float, float, float]:
        s = self.s
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.s = s
        w = s / 2147483648.0 - 1.0
        self.p0 = 0.99765 * self.p0 + w * 0.0990460
        self.p1 = 0.96300 * self.p1 + w * 0.2965164
        self.p2 = 0.57000 * self.p2 + w * 1.0526913
        pink = self.p0 + self.p1 + self.p2 + w * 0.1848
        self.brown = (self.brown + 0.02 * w) / 1.02
        return pink, self.brown, w


_NORM: dict[int, tuple[float, float, float]] = {}


def _noise_norm(sr: float) -> tuple[float, float, float]:
    key = int(sr)
    if key not in _NORM:
        g = _NoiseGen(12345)
        n, skip = int(sr * 2.0), int(sr * 0.5)
        acc = [0.0, 0.0, 0.0]
        for i in range(n):
            p, b, w = g.nxt()
            if i < skip:
                continue
            acc[0] += p * p
            acc[1] += b * b
            acc[2] += w * w
        cnt = float(n - skip)
        _NORM[key] = tuple(1.0 / math.sqrt(max(a / cnt, 1e-12)) for a in acc)  # type: ignore[assignment]
    return _NORM[key]


def noise_bed(x: list[float], sr: float, P: dict) -> list[float]:
    t = round(P["nb_type"])
    norm = _noise_norm(sr)[t]
    gain = 10 ** (max(-60.0, min(0.0, P["nb_level"])) / 20.0) * max(0.0, min(1.0, P["nb_mix"] / 100.0))
    lo, hi = Bq(highpass(sr, P["nb_lo"], 0.7071)), Bq(lowpass(sr, P["nb_hi"], 0.7071))
    g = _NoiseGen(0x9E3779B9)
    out = []
    for v in x:
        s = g.nxt()[t] * norm
        out.append(v + hi.p(lo.p(s)) * gain)
    return out


def limiter(x: list[float], sr: float, ceil_db: float, on: bool = True) -> list[float]:
    look = max(8, round(0.0015 * sr))
    rc = 1.0 - math.exp(-1.0 / (0.080 * sr))
    c = 10 ** (max(-12.0, min(0.0, ceil_db)) / 20.0)
    tr, mr, dl = [1.0] * (look + 1), [1.0] * look, [0.0] * look
    tp = mp = dp = 0
    cur, rel_g, avg_sum = 1.0, 1.0, float(look)
    out = []
    for v in x + [0.0] * look:
        pk = abs(v)
        tgt = c / pk if (on and pk > c) else 1.0
        outgoing = tr[tp]
        tr[tp] = tgt
        tp = (tp + 1) % (look + 1)
        if outgoing <= cur:
            cur = min(tr)
        else:
            cur = min(cur, tgt)
        avg_sum += cur - mr[mp]
        mr[mp] = cur
        mp = (mp + 1) % look
        avg = avg_sum / look
        rel_g = avg if avg < rel_g else rel_g + (avg - rel_g) * rc
        d = dl[dp]
        dl[dp] = v
        dp = (dp + 1) % look
        out.append(d * rel_g)
    return out[look:]  # latency compensated


def _ntf(shape: int, sr: float) -> list[float]:
    ntf = [0.0] * 4
    order = 0

    def add_pair(hz: float) -> None:
        nonlocal order
        th = TWO_PI * min(hz, sr * 0.45) / sr
        c = -2.0 * math.cos(th)
        poly, out = [0.0] * 7, [0.0] * 7
        poly[0] = 1.0
        for i in range(order):
            poly[i + 1] = ntf[i]
        for i in range(order + 1):
            out[i] += poly[i]
            out[i + 1] += c * poly[i]
            out[i + 2] += poly[i]
        order += 2
        for i in range(order):
            ntf[i] = out[i + 1]

    if shape == 1:
        add_pair(3500.0)
    elif shape == 2:
        ntf[0], order = -0.85, 1
    elif shape == 3:
        add_pair(2600.0)
        add_pair(4600.0)
    return ntf[:order]


def prodither(x: list[float], sr: float, bits: int, shape: int, amount: int, blank: bool) -> list[float]:
    if bits == 2:
        return x
    q = 1.0 / 32768.0 if bits == 0 else 1.0 / 8388608.0
    scale = (0.0, 1.0, 2.0)[amount]
    ntf = _ntf(shape, sr)
    err = [0.0] * 4
    rng, silent_run, thresh = 2463534242, 0, max(1, int(0.05 * sr))
    out = []

    def r01() -> float:
        nonlocal rng
        s = rng
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        rng = s
        return s / 4294967296.0

    for v in x:
        silent_run = min(silent_run + 1, 1 << 30) if abs(v) < 1e-6 else 0
        if blank and silent_run >= thresh:
            err = [0.0] * 4
            out.append(v)
            continue
        u = v
        for t, a in enumerate(ntf):
            u += a * err[t]
        d = (r01() - r01()) * scale * q
        y = round((u + d) / q) * q
        err = [y - u] + err[:3]
        out.append(y)
    return out


def run_style(x: list[float], sr: float, params: dict) -> tuple[list[float], dict]:
    """Run the whole strip. `params` is a merged defaults+style dict (see get_style)."""
    P, used = params, []
    y = x
    if not P["in_bypass"]:
        y = input_trim(y, sr, P["in_gain"], bool(round(P["in_xfmr"]))); used.append("trim")
    if not P["hpf_bypass"]:
        y = run(y, highpass(sr, max(20.0, min(500.0, P["hpf_freq"])), max(0.5, min(2.0, P["hpf_q"])))); used.append("hpf")
    if not P["eq_bypass"]:
        y = eq4(y, sr, P); used.append("eq")
    if not P["mb_bypass"]:
        y = multiband(y, sr, P); used.append("multiband")
    if not P["ds_bypass"]:
        y = deess(y, sr, P); used.append("deess")
    if not P["sat_bypass"]:
        y = saturate_sv(y, sr, round(P["sat_mode"]), P["sat_drive"], P["sat_mix"]); used.append("sat")
    if not P["nb_bypass"]:
        y = noise_bed(y, sr, P); used.append("noise")
    og = 10 ** (P["out_gain"] / 20.0)
    if og != 1.0:
        y = [v * og for v in y]
    if P["lim_on"]:
        y = limiter(y, sr, P["lim_ceil"]); used.append("limiter")
    if not P["pd_bypass"]:
        y = prodither(y, sr, round(P["pd_bits"]), round(P["pd_shape"]), round(P["pd_amount"]),
                      bool(round(P["pd_blank"]))); used.append("prodither")
    return y, {"modules": used, "formant": "not ported (bypassed in every preset)"}
