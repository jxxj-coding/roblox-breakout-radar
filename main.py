#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) per input file and writes a ranked shortlist of
game ids (at most 10, only games under 25,000 total visits) per output file.

How it decides: each eligible game gets a breakout probability from a
regularized logistic model fitted on the 12 public practice snapshots
(their outcomes are known). The model looks at the game's recent daily
visits after removing one-day spikes, the slope of its growth, how close
it already is to 100,000 visits, its favorites share and session length
(staying power), and how old it is. A second, week-level check measures
the platform-wide drift from the established games: in a week where
everything is flat and weak, nothing breaks out, and the only passing
answer is an empty list, so the program outputs one. Otherwise the
number of picks is chosen to maximize the expected DCG-style score,
simulated with a fixed-seed random draw so the output is byte-identical
on every run.

Usage: python3 main.py [--input DIR] [--output DIR]
Defaults: /input and /output (the grader's mounts). Every *.in file in
the input directory produces a same-named *.out file in the output
directory. Standard library only, no network, deterministic.
"""

import json
import math
import os
import random
import statistics
import sys

# --------------------------------------------------------------------------
# Fitted model (logistic regression, L2 = 0.5, trained on the 12 public
# practice snapshots: 2,325 eligible games, 68 breakouts).
#
# Feature order, then the per-feature mean and standard deviation used to
# standardize, then the coefficients. W[0] is the intercept.
# --------------------------------------------------------------------------

FEATURES = [
    "base", "last3c", "slope", "slope7", "accel", "gratio", "spike",
    "spike_last", "days_since_max", "fav", "sess", "age", "visits",
    "nz", "is_new", "fav_new", "sess_new", "slope_nz", "base_slope",
    "consec", "logneed", "logproj", "drift", "pct_base", "pct_slope",
    "pct_fav", "pct_sess", "pct_need", "pct_proj", "qual", "logneed2",
    "slope_need", "new_need", "new_base",
]

MEAN = [
    4.3511, 4.3665, 0.0138, 0.0138, 0.0031, 0.7926, 1.3447, 0.3110,
    5.4628, 0.0525, 13.8987, 3.5728, 8.0603, 11.9316, 0.1273, 0.0066,
    1.7004, 0.0374, 0.0815, 0.0267, 3.6059, 9.0371, 1.2361, 0.5058,
    0.5041, 0.5026, 0.5045, 0.5026, 0.5026, 0.8678, 15.8160, 0.0256,
    0.5243, 0.4062,
]

SCALE = [
    1.8094, 1.8189, 0.0719, 0.1038, 0.1041, 1.7386, 1.2130, 0.4629,
    4.7122, 0.0298, 7.7481, 1.5817, 1.3150, 4.0278, 0.3333, 0.0206,
    5.2283, 0.1771, 0.4110, 0.1715, 1.6772, 1.5008, 0.2122, 0.2848,
    0.2888, 0.2887, 0.2883, 0.2887, 0.2887, 0.8429, 13.0278, 0.1923,
    1.5918, 1.4955,
]

WEIGHTS = [
    -6.0803,  # intercept
    -0.4864, -0.1545, 0.5617, 0.3034, -0.9050, -0.6083, -0.2785,
    0.1198, -0.9489, 0.2297, -0.1766, -0.8129, 0.3099, 0.0414,
    0.3882, -0.1690, 0.2053, 0.1963, 0.9178, -0.0189, 0.0342,
    0.6523, 0.2421, 0.3364, -0.9348, 0.7385, 0.6482, -0.8217,
    -0.0092, -0.2770, 0.1545, -0.4772, 0.3709, 0.0538,
]

# A week is treated as a no-breakout week (answer: empty list) only when
# all three drift measures sit below these cutoffs at once. On the 12
# practice weeks this fires exactly on the three no-breakout weeks and
# on no other week.
GATE_DRIFT_ALL = 1.07
GATE_DRIFT_EST = 0.98
GATE_MED_EST = 0.89

SIMS = 400
SEED = 12345


def log1p(x):
    return math.log1p(x)


def despike(series):
    """Return the series with any one-day spike replaced by the median
    of the last five days (a spike is a day over 3x that median)."""
    tail = series[-5:] if len(series) >= 5 else list(series)
    mid = statistics.median(tail)
    cap = 3.0 * max(mid, 1.0)
    return [mid if v > cap else v for v in series]


def trend(days, values):
    """Least-squares slope of values against days (both lists)."""
    if len(days) < 3:
        return 0.0
    mx = sum(days) / len(days)
    my = sum(values) / len(values)
    den = sum((x - mx) ** 2 for x in days)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(days, values)) / den


def describe(game, platform_drift):
    """Feature dict for one eligible game."""
    raw = [float(v) for v in game["daily_visits"]]
    n = len(raw)
    flat = despike(raw)
    live = sum(1 for v in raw if v > 0)
    first_live = next((i for i, v in enumerate(raw) if v > 0), 0)

    recent = statistics.median(flat[-5:])
    last3 = sum(flat[-3:]) / 3.0
    last7 = sum(flat[-7:]) / 7.0
    first7 = sum(flat[:7]) / 7.0 if n >= 7 else sum(flat) / n

    # Growth slope on the log scale, over the days since launch, with
    # the slope shrunk toward zero for very new games (two or three
    # noisy days say little about a launch's trajectory).
    days = list(range(first_live, n))
    logs = [math.log(flat[i] + 1.0) for i in days]
    shrink = min(1.0, max(live, 1) / 7.0)
    slope = trend(days, logs) * shrink
    days7 = list(range(max(first_live, n - 7), n))
    logs7 = [math.log(flat[i] + 1.0) for i in days7]
    slope7 = trend(days7, logs7) * shrink
    days0 = list(range(first_live, min(n, 7)))
    logs0 = [math.log(flat[i] + 1.0) for i in days0]
    slope0 = trend(days0, logs0) * shrink

    peak = max(raw)
    peak_at = raw.index(peak)
    fav_rate = game.get("favorites", 0) / max(game["visits"], 1)
    minutes = game.get("avg_session_min", 0)
    fresh = 1.0 if live <= 4 else 0.0
    total = game["visits"]

    # How many times must the recent level multiply for the game to
    # reach 100,000 visits in the next 30 days?
    level = max(last3, 5.0)
    need = max((100000.0 - total) / (30.0 * level), 0.05)
    # Projected total if growth keeps running at the fitted rate.
    boost = math.exp(min(max(slope, 0.0), 0.15) * 10.0)
    projected = total + 30.0 * last3 * boost

    return {
        "base": log1p(recent),
        "last3c": log1p(last3),
        "slope": slope,
        "slope7": slope7,
        "accel": slope7 - slope0,
        "gratio": log1p(last7) - log1p(first7),
        "spike": log1p(peak / max(recent, 1.0)),
        "spike_last": 1.0 if peak_at >= n - 2 else 0.0,
        "days_since_max": n - 1 - peak_at,
        "fav": fav_rate,
        "sess": minutes,
        "age": math.log(game["days_since_release"]),
        "visits": log1p(total),
        "nz": live,
        "is_new": fresh,
        "fav_new": fav_rate * fresh,
        "sess_new": minutes * fresh,
        "slope_nz": slope * math.log(max(live, 1)),
        "base_slope": log1p(recent) * slope,
        "consec": sum(1 for v in flat[-3:] if v > 2.0 * max(recent, 1.0)),
        "logneed": math.log(need),
        "logproj": log1p(projected),
        "drift": platform_drift,
    }


def week_drift(games):
    """Platform drift: total daily visits, second half over first half,
    for all games and for the established (>= 25k visits) games, plus
    the median per-game drift among established games."""
    def ratio(group):
        if not group:
            return 1.0
        width = len(group[0]["daily_visits"])
        half = width // 2
        early = sum(sum(g["daily_visits"][:half]) for g in group)
        late = sum(sum(g["daily_visits"][half:]) for g in group)
        return late / max(early, 1.0)

    big = [g for g in games if g["visits"] >= 25000]
    drifts = []
    for g in big:
        width = len(g["daily_visits"])
        half = width // 2
        early = sum(g["daily_visits"][:half])
        if early > 0:
            drifts.append(sum(g["daily_visits"][half:]) / early)
    med = statistics.median(drifts) if drifts else 1.0
    return ratio(games), ratio(big), med


def breakout_chance(feat):
    """Logistic probability from the fitted coefficients."""
    z = WEIGHTS[0]
    for name, w, mu, sd in zip(FEATURES, WEIGHTS[1:], MEAN, SCALE):
        z += w * (feat[name] - mu) / sd
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def discount(i):
    return 1.0 / math.log2(i + 2)


def expected_score(probs, k, draws):
    """Expected DCG-style score of the top-k picks, simulated from the
    per-game breakout probabilities (draws: list of boolean lists)."""
    if k == 0:
        return sum(1.0 for d in draws if not any(d)) / len(draws)
    total = 0.0
    for d in draws:
        got = sum(discount(i) for i in range(min(k, len(d))) if d[i])
        broke = sum(d)
        if broke == 0:
            continue
        span = max(k, min(broke, 10))
        denom = sum(discount(i) for i in range(span))
        total += got / denom
    return total / len(draws)


def choose_picks(chances):
    """How many of the ranked games to output: the k (0..10) with the
    best expected score under the model's probabilities."""
    order = sorted(range(len(chances)),
                   key=lambda i: (-chances[i], i))
    ranked = [chances[i] for i in order]
    rng = random.Random(SEED)
    draws = [[rng.random() < p for p in ranked] for _ in range(SIMS)]
    best_k, best_ev = 0, expected_score(ranked, 0, draws)
    for k in range(1, min(10, len(ranked)) + 1):
        ev = expected_score(ranked, k, draws)
        if ev > best_ev:
            best_k, best_ev = k, ev
    return [order[i] for i in range(best_k)]


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift_all, drift_est, med_est = week_drift(games)
    if (drift_all < GATE_DRIFT_ALL and drift_est < GATE_DRIFT_EST
            and med_est < GATE_MED_EST):
        return []

    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []

    raw_feats = [describe(g, drift_all) for g in eligible]

    # Within-snapshot percentile features.
    def share(values, value):
        ordered = sorted(values)
        return sum(1 for v in ordered if v <= value) / len(ordered)

    pools = {
        "base": [f["base"] for f in raw_feats],
        "slope": [f["slope"] for f in raw_feats],
        "fav": [f["fav"] for f in raw_feats],
        "sess": [f["sess"] for f in raw_feats],
        "logneed": [f["logneed"] for f in raw_feats],
        "logproj": [f["logproj"] for f in raw_feats],
    }
    for f in raw_feats:
        f["pct_base"] = share(pools["base"], f["base"])
        f["pct_slope"] = share(pools["slope"], f["slope"])
        f["pct_fav"] = share(pools["fav"], f["fav"])
        f["pct_sess"] = share(pools["sess"], f["sess"])
        f["pct_need"] = share(pools["logneed"], f["logneed"])
        f["pct_proj"] = share(pools["logproj"], f["logproj"])
        f["qual"] = f["fav"] * f["sess"]
        f["logneed2"] = f["logneed"] ** 2
        f["slope_need"] = f["slope"] * f["logneed"]
        f["new_need"] = f["is_new"] * f["logneed"]
        f["new_base"] = f["is_new"] * f["base"]

    chances = [breakout_chance(f) for f in raw_feats]
    picked = choose_picks(chances)
    return [eligible[i]["id"] for i in picked]


def main(argv):
    # argv arrives without the program name (sys.argv[1:]).
    in_dir = "/input"
    out_dir = "/output"
    if len(argv) > 0:
        in_dir = argv[0]
    if len(argv) > 1:
        out_dir = argv[1]
    if not os.path.isdir(in_dir):
        # Fallback: input files sitting next to this script.
        in_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = in_dir
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
