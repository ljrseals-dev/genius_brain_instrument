"""Frontline rock-vocal chain: Python port of Frontline Source/dsp/Chain.h (original plugin: JUCE/C++).

Order (as in the header): input gain -> Grit (tanh, antiderivative anti-aliased) -> gentle expander
(-55 dBFS, up to 12 dB) -> low cut + 300 Hz cut -> de-esser (6.5 kHz) -> peak compressor -> body 150 Hz /
presence 4 kHz / air 11 kHz -> parallel slap + 4-line FDN plate -> output -> sample-peak limiter (-1 dBFS).

Port notes: the plugin glides parameters over ~10 ms; here they are static. A mono stem is treated as a
stereo pair of identical channels, so the plate's left/right outputs differ (as they would in the plugin for a
dual-mono input). The limiter is a sample-peak design, not true-peak, exactly as upstream says."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .voicechain import Bq, bandpass, highpass, highshelf, peak

CATALOG = Path(__file__).parent / "frontline_data" / "presets_v1.json"
CEILING = 0.891251


def _digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_catalog() -> dict:
    doc = json.loads(CATALOG.read_text())
    if _digest(doc) != doc.get("sha256"):
        raise ValueError("frontline preset catalog digest mismatch; refusing to load")
    return doc


def preset_ids() -> list[str]:
    return [p["id"] for p in load_catalog()["presets"]]


def get_preset(preset_id: str) -> dict:
    doc = load_catalog()
    for p in doc["presets"]:
        if p["id"] == preset_id:
            return {"id": p["id"], "name": p["name"], "params": {**doc["defaults"], **p["values"]}}
    raise KeyError(f"unknown frontline preset {preset_id!r}; choose from {preset_ids()}")


# ---------------- helpers ----------------
def _db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _gain_to_db(g: float) -> float:
    return 20.0 * math.log10(max(g, 1e-6))


def _tc(seconds: float, sr: float) -> float:
    return math.exp(-1.0 / (seconds * sr))


def _integral(x: float) -> float:
    a = abs(x)
    return a + math.log1p(math.exp(-2.0 * a)) - math.log(2.0)


class _Delay:
    def __init__(self, n: int) -> None:
        self.buf = [0.0] * max(n, 2)
        self.pos = 0

    def read(self, samples: float) -> float:
        n = float(len(self.buf))
        r = self.pos - min(max(samples, 1.0), n - 2.0)
        if r < 0:
            r += n
        i = int(r) % len(self.buf)
        frac = r - math.floor(r)
        return self.buf[i] + frac * (self.buf[(i + 1) % len(self.buf)] - self.buf[i])

    def write(self, x: float) -> None:
        self.buf[self.pos] = x
        self.pos = (self.pos + 1) % len(self.buf)


class _Plate:
    N = 4

    def __init__(self, sr: float, rt60: float) -> None:
        ms, dms = (29.7, 37.1, 41.1, 43.7), (5.0, 1.7)
        self.len = [m * sr / 1000.0 for m in ms]
        self.line = [_Delay(int(L) + 4) for L in self.len]
        self.dlen = [m * sr / 1000.0 for m in dms]
        self.diff = [_Delay(int(L) + 4) for L in self.dlen]
        self.lp = [0.0] * 4
        self.gain = [10.0 ** (-3.0 * L / (sr * rt60)) for L in self.len]

    def process(self, x: float) -> tuple[float, float]:
        for i in range(2):
            d = self.diff[i].read(self.dlen[i])
            v = x + 0.6 * d
            self.diff[i].write(v)
            x = d - 0.6 * v
        o = []
        for i in range(4):
            self.lp[i] += 0.55 * (self.line[i].read(self.len[i]) - self.lp[i])
            o.append(self.lp[i] * self.gain[i])
        s = 0.5 * (o[0] + o[1] + o[2] + o[3])
        for i in range(4):
            self.line[i].write(x + o[i] - s)
        return 0.5 * (o[0] + o[2]), 0.5 * (o[1] + o[3])


def run_frontline(x: list[float], sr: float, params: dict) -> tuple[list[float], list[float], dict]:
    """Returns (left, right, report). `params` as from get_preset()['params']."""
    P = params
    clean, bite, sq, grit = P["clean"] / 10.0, P["bite"] / 10.0, P["squeeze"] / 10.0, P["grit"] / 10.0
    in_gain, out_gain = _db_to_gain(P["input_db"]), _db_to_gain(P["output_db"])
    drive, grit_mix = 1.0 + 5.0 * grit, grit
    hp = Bq(highpass(sr, 80.0 + 50.0 * clean, 0.707))
    mud = Bq(peak(sr, 300.0, 1.2, -6.0 * clean))
    w = 2 * math.pi * 6500.0 / sr
    al = math.sin(w) / (2 * 1.4)
    a0 = 1 + al
    ess_band = Bq((al / a0, 0.0, -al / a0, -2 * math.cos(w) / a0, (1 - al) / a0))
    body = Bq(peak(sr, 150.0, 0.8, 1.5))
    presence = Bq(peak(sr, 4000.0, 0.9, 5.0 * bite))
    air = Bq(highshelf(sr, min(11000.0, 0.45 * sr), 0.70710678, 3.0 * bite))
    thresh_db, ratio, makeup = -10.0 - 18.0 * sq, 1.0 + 3.5 * sq, _db_to_gain(7.0 * sq)
    a_comp, r_comp = _tc(0.008, sr), _tc(0.12, sr)
    a_gate, r_gate = _tc(0.001, sr), _tc(0.15, sr)
    a_ess, r_ess = _tc(0.001, sr), _tc(0.06, sr)
    r_lim = _tc(0.08, sr)
    smooth = 1.0 - _tc(0.02, sr)
    slap = _Delay(int(0.2 * sr) + 4)
    slap_hp = Bq(highpass(sr, 200.0, 0.707))
    slap_samples = P["slap_ms"] * sr / 1000.0
    plate = _Plate(sr, P["plate_sec"])
    slap_lvl, plate_lvl = P["slap_level"], P["plate_level"]
    prev_x = 0.0
    env_gate = env_comp = env_ess = slap_lp = 0.0
    gate_gain = lim_gain = 1.0
    outl, outr = [], []
    for v in x:
        s = v * in_gain
        # 1. character first: ADAA tanh
        xx = s * drive
        d = xx - prev_x
        y = math.tanh(0.5 * (xx + prev_x)) if abs(d) < 1e-4 else (_integral(xx) - _integral(prev_x)) / d
        prev_x = xx
        s += grit_mix * (y / drive - s)
        # 2. expander
        lvl = abs(s)
        env_gate = lvl + (a_gate if lvl > env_gate else r_gate) * (env_gate - lvl)
        under = min(0.0, _gain_to_db(env_gate) + 55.0)
        gate_gain += smooth * (_db_to_gain(max(under, -12.0)) - gate_gain)
        # 3. corrective EQ + de-esser
        s = mud.p(hp.p(s * gate_gain))
        ess = ess_band.p(s)
        a = abs(ess)
        env_ess = a + (a_ess if a > env_ess else r_ess) * (env_ess - a)
        over_e = max(0.0, _gain_to_db(env_ess) + 28.0)
        s -= (1.0 - _db_to_gain(-min(6.0, over_e * 0.6))) * ess
        # 4. compressor
        a = abs(s)
        env_comp = a + (a_comp if a > env_comp else r_comp) * (env_comp - a)
        over = max(0.0, _gain_to_db(env_comp) - thresh_db)
        g = _db_to_gain(-over * (1.0 - 1.0 / ratio)) * makeup
        # 5. tonal EQ
        s = air.p(presence.p(body.p(s * g)))
        # 6. space, in parallel
        slap_lp += 0.45 * (slap_hp.p(slap.read(slap_samples)) - slap_lp)
        slap.write(s)
        pl, pr = plate.process(s)
        xl = s + slap_lvl * slap_lp + plate_lvl * pl
        xr = s + slap_lvl * slap_lp + plate_lvl * pr
        # 7. output + sample-peak limiter at -1 dBFS
        xl *= out_gain
        xr *= out_gain
        pk = max(abs(xl), abs(xr))
        need = CEILING / pk if pk > CEILING else 1.0
        lim_gain = need if need < lim_gain else need + r_lim * (lim_gain - need)
        outl.append(xl * lim_gain)
        outr.append(xr * lim_gain)
    return outl, outr, {"chain": "frontline", "stages": ["grit", "expander", "eq+deess", "compressor",
                                                         "tonal eq", "slap+plate", "limiter"],
                        "limiter": "sample-peak, not true-peak (as upstream)"}
