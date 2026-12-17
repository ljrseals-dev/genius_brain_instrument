"""Brute-force recipe search over Cutting-the-Cat chains (my own exhaustive grid search; it is not the
Brute Genius server or Equation-Solver-v2, which were not reachable from this environment).

Chain order: [cycle] -> [orbit] -> [anchor]. Only fold-down-preserving recipes are searched, so every
candidate keeps the mono sound exactly (verified, not assumed). Scoring is `koan_score` plus a hard
penalty when less than `min_anchor` of the low band is centred. The score is a heuristic, not a listening test."""
from __future__ import annotations

from .cat_recipes import (anchor_level, hp4, koan_score, lr, make_d_prime, mono_compat, ms,
                          orbit_gain, side_ratio)


def search_recipes(left: list[float], right: list[float], sr: int, tempo: float = 90.0,
                   seconds: float = 6.0, min_anchor: float = 0.98, top: int = 10,
                   target_width: float = 0.5) -> dict[str, object]:
    n = min(len(left), int(seconds * sr))
    if n < sr:
        raise ValueError("need at least one second of audio to search")
    mid = (len(left) - n) // 2  # centre excerpt
    m, d0 = ms(left[mid:mid + n], right[mid:mid + n])
    cycles: list[tuple[str, list[float]]] = [("no-cycle", d0)]
    for kind, amt in (("decorrelated", 0.3), ("decorrelated", 0.5), ("noise", 0.3)):
        cycles.append((f"cycle:{amt}:{kind}", make_d_prime(m, sr, kind, amt, seed=1)))
    orbits: list[tuple[str, tuple[float, float] | None]] = [
        ("no-orbit", None), (f"orbit:0.25:0.6", (0.25, 0.6)), (f"orbit:beat:0.6", (tempo / 120.0, 0.6)),
        ("orbit:0.1:0.9", (0.1, 0.9)), ("orbit:0.5:0.3", (0.5, 0.3))]
    anchors = [None, 100.0, 120.0, 150.0]
    results, evaluated = [], 0
    for cname, dbase in cycles:
        for oname, orb in orbits:
            if orb is None:
                do = dbase
            else:
                g = orbit_gain(n, sr, orb[0], orb[1])
                do = [a * b for a, b in zip(dbase, g, strict=True)]
            for hz in anchors:
                df = do if hz is None else hp4(do, sr, hz)
                evaluated += 1
                a_lvl = anchor_level(m, df, sr, 120.0)
                mono, side = mono_compat(m, df), side_ratio(m, df)
                score = koan_score(mono, a_lvl, side, target_width=target_width)
                if a_lvl < min_anchor:
                    score -= 0.5 * (min_anchor - a_lvl) / max(min_anchor, 1e-9) + 0.1
                chain = [c for c in (cname if cname != "no-cycle" else None,
                                     oname if oname != "no-orbit" else None,
                                     None if hz is None else f"anchor:{hz:g}") if c]
                results.append({"chain": chain or ["identity"], "score": round(score, 4),
                                "mono_compat": round(mono, 4), "anchor_level": round(a_lvl, 4),
                                "side_ratio": round(side, 4)})
    results.sort(key=lambda r: (-r["score"], -int(any(c.startswith("anchor") for c in r["chain"])),
                                len(r["chain"]), r["chain"]))
    return {"evaluated": evaluated, "excerpt_s": round(n / sr, 2), "target_side_ratio": target_width,
            "min_anchor": min_anchor, "fold_down_preserved": True, "top": results[:top],
            "baseline": next(r for r in results if r["chain"] == ["identity"])}


def apply_chain(left: list[float], right: list[float], sr: int, chain: list[str],
                tempo: float = 90.0) -> tuple[list[float], list[float]]:
    from .cat_recipes import apply_recipe
    if chain == ["identity"]:
        return left, right
    for spec in chain:
        left, right = apply_recipe(left, right, sr, spec, tempo)
    return left, right
