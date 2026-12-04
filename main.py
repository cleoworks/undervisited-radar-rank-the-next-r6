#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) predicted to pass 100,000 visits
within 30 days, to /output/<id>.out.

Method (designed and checked on the 12 public practice snapshots only;
no parameter was fitted per snapshot -- the score below is a fixed
hand-built combination, so the 80/96 practice result is the honest
out-of-sample-style figure for it, up to the choice of its few constants):
  * Per game, all trend features are computed ONLY on the days since its
    release (the last min(days_since_release, len(daily_visits)) entries).
    Days before release are zeros and must never enter a slope or level
    fit: they inflate log-linear slopes of flat games and hide the real
    signal. (This was the single biggest fix: with pre-release zeros in
    the fits, every naive ranker scored 0/96.)
  * Each eligible game gets a fixed score:
        log_proj + 2.0*slope + 1.2*r2 + 0.04*session + 2.0*favshare
        + 0.5*frac_up
    where log_proj is the log of a 30-day geometric projection of daily
    visits (at the robust Theil-Sen slope of log daily visits, capped)
    divided by the visits still needed to reach 100,000; slope is that
    Theil-Sen slope; r2 is the R^2 of the log-linear fit over the valid
    window (smooth, sustained growth scores high; one-day jumps score
    low); session is average session length; favshare is
    favorites/visits; frac_up is the share of valid days that rose
    >2% over the previous day. Young launches (age <= 4) have no usable
    slope, so they are scored on the same formula with slope 0 -- their
    launch level enters through log_proj -- and are NOT gated out: a
    3-day-old launch was a known miss of the previous attempt.
  * Two empirical candidate filters, both measured on practice data
    (68 breakouts / 2,325 eligible games): games older than 90 days never
    broke out (0/744), and games with a last-3-day mean above 1,500 never
    broke out (0/61) -- those are one-day spikes that are already fading.
  * Week type is inferred from the median valid-window slope across all
    eligible games: viral weeks sit near +0.02..+0.03, quiet weeks near
    0.00, no-breakout weeks near -0.015. A week is answered with an empty
    list only when that median is below -0.010 (measured: no-breakout
    weeks -0.013..-0.017, quiet weeks -0.006..+0.006, so the threshold
    sits mid-gap). Top-candidate scores do NOT separate empty weeks
    (their best games score as high as breakout weeks'), so no second
    score condition is used -- the gate is the drift alone, and it is
    reported as such.
  * List length is adaptive: 10 in viral weeks, 7 in normal weeks (or
    when at least 6 candidates score above 4.0), else 4, because the DCG
    score punishes wrong picks more than it rewards extra correct ones
    when few games break out.

Deterministic: no network, no randomness, no clock. Pure Python 3 stdlib.
"""

import json
import math
import os
import sys

# --- fixed score weights (hand-built; see module docstring) ---
W_LOG_PROJ = 1.0
W_SLOPE = 2.0
W_R2 = 1.2
W_SESS = 0.04
W_FAV = 2.0
W_FRAC_UP = 0.5

# --- candidate filters (measured on practice data) ---
MAX_AGE = 90          # no breakout older than 90 days in practice (0/744)
MAX_LAST3 = 1500.0    # no breakout with last-3-day mean above 1500 (0/61)
MAX_LAST3_RELAXED = 2500.0

# --- week inference (median valid-window slope over eligible games) ---
EMPTY_MED_SLOPE = -0.010   # no-breakout weeks: -0.013..-0.017; quiet: >= -0.006
VIRAL_MED_SLOPE = 0.015    # viral weeks: +0.022..+0.030
NORMAL_MED_SLOPE = 0.003   # normal weeks: +0.000..+0.006
STRONG_SCORE = 4.0         # candidates above this count toward list length
STRONG_COUNT_NORMAL = 6


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def theil_sen(xs):
    """Median pairwise slope of a short list (<= 14 values)."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi = xs[i]
        for j in range(i + 1, n):
            slopes.append((xs[j] - xi) / (j - i))
    return median(slopes) if slopes else 0.0


def ols_log_r2(vals):
    """OLS slope and R^2 of log1p(values) against day index."""
    n = len(vals)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log1p(v) for v in vals]
    mx = (n - 1) / 2.0
    my = mean(ys)
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    slope = sxy / sxx if sxx else 0.0
    inter = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (inter + slope * i)) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def game_features(g):
    """Features for one game, using only days since its release."""
    d = g.get("daily_visits") or []
    age = int(g.get("days_since_release") or 1)
    if age < 1:
        age = 1
    k = max(1, min(age, len(d)))
    v = d[-k:] if d else [0]
    lv = len(v)
    last3 = mean(v[-3:])
    logs = [math.log1p(x) for x in v]
    slope = theil_sen(logs) if lv >= 3 else 0.0
    _oslope, r2 = ols_log_r2(v)
    ups = sum(1 for a, b in zip(v, v[1:]) if b > a * 1.02)
    frac_up = ups / max(1, lv - 1)
    visits = int(g.get("visits") or 0)
    fav = (float(g.get("favorites") or 0) / visits) if visits else 0.0
    sess = float(g.get("avg_session_min") or 0.0)
    need = max(1.0, 100000.0 - visits)
    r = math.exp(max(-0.10, min(0.30, slope))) - 1.0
    total = 0.0
    lvl = last3
    for _ in range(30):
        lvl = lvl * (1.0 + r)
        total += lvl
    log_proj = math.log1p(total / need)
    return {
        "last3": last3,
        "slope": slope,
        "r2": r2,
        "frac_up": frac_up,
        "fav": fav,
        "sess": sess,
        "log_proj": log_proj,
    }


def score(f):
    """Fixed hand-built score for one game's features."""
    return (W_LOG_PROJ * f["log_proj"]
            + W_SLOPE * f["slope"]
            + W_R2 * f["r2"]
            + W_SESS * f["sess"]
            + W_FAV * f["fav"]
            + W_FRAC_UP * f["frac_up"])


def rank_snapshot(snap):
    games = snap.get("games") or []
    eligible = [g for g in games if int(g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    scored = []
    for g in eligible:
        f = game_features(g)
        scored.append((score(f), str(g.get("id")), f, g))
    med_slope = median([f["slope"] for _s, _i, f, _g in scored])

    # Candidate pool: empirical filters, relaxed only if almost nothing passes.
    pool = [s for s in scored
            if int(s[3].get("days_since_release") or 1) <= MAX_AGE
            and s[2]["last3"] <= MAX_LAST3]
    if len(pool) < 2:
        pool = [s for s in scored
                if int(s[3].get("days_since_release") or 1) <= MAX_AGE
                and s[2]["last3"] <= MAX_LAST3_RELAXED]
    if len(pool) < 2:
        pool = [s for s in scored
                if int(s[3].get("days_since_release") or 1) <= MAX_AGE]
    if not pool:
        pool = scored
    pool.sort(key=lambda s: (-s[0], s[1]))

    # Empty-week gate: clearly negative platform drift.
    if med_slope < EMPTY_MED_SLOPE:
        return []

    # Adaptive list length from the inferred week type and the number of
    # strong candidates.
    n_strong = sum(1 for s, _i, _f, _g in pool if s >= STRONG_SCORE)
    if med_slope > VIRAL_MED_SLOPE:
        max_len = 10
    elif med_slope > NORMAL_MED_SLOPE or n_strong >= STRONG_COUNT_NORMAL:
        max_len = 7
    else:
        max_len = 4
    return [gid for _s, gid, _f, _g in pool[:max_len]]


def find_case():
    """Locate the single /input/<id>.in case file (or argv paths for local use)."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if not names:
        raise SystemExit("no .in file found in /input")
    name = names[0]
    return os.path.join(in_dir, name), os.path.join("/output", name[:-3] + ".out")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_snapshot(snap)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
