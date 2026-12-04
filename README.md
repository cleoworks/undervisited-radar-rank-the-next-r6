# Undervisited Radar — Rank the Next Roblox Breakout

A small deterministic Python program (stdlib only, no network, no randomness,
no clock) that reads one snapshot of Roblox games from `/input/<id>.in` and
writes a ranked list of at most 10 game ids to `/output/<id>.out`: the games
under 25,000 total visits it expects to pass 100,000 visits within 30 days,
likeliest first. An empty list is written when the week looks like a
no-breakout week.

## How it works

1. **Valid window only.** Every trend feature is computed on the days since
   a game's release — the last `min(days_since_release, len(daily_visits))`
   entries. Days before release are zeros; including them in a slope or
   level fit inflates the slopes of flat games and hides the real signal.
   This was the single biggest fix found while building: with pre-release
   zeros in the fits, every naive ranker scored 0/96 on practice.
2. **Score.** Each eligible game gets a fixed hand-built score:
   `log_proj + 2.0*slope + 1.2*r2 + 0.04*session + 2.0*favshare + 0.5*frac_up`,
   where `log_proj` is the log of a 30-day geometric projection of daily
   visits (at the robust Theil–Sen slope of log daily visits, capped)
   divided by the visits still needed to reach 100,000; `slope` is that
   Theil–Sen slope; `r2` is the R² of the log-linear fit over the valid
   window (smooth, sustained growth scores high; one-day jumps score low);
   `session` is average session length; `favshare` is favorites/visits;
   `frac_up` is the share of valid days that rose >2% over the previous
   day. Young launches (age ≤ 4 days) have no usable slope, so they are
   scored with slope 0 — their launch level enters through `log_proj` —
   and are never gated out.
3. **Candidate filters** (measured on the 12 practice snapshots: 68
   breakouts / 2,325 eligible games): games older than 90 days never broke
   out (0/744), and games with a last-3-day mean above 1,500 never broke
   out (0/61) — those are one-day spikes already fading.
4. **Week type.** The median valid-window slope across eligible games
   infers the week: viral weeks sit near +0.02…+0.03, quiet weeks near
   0.00, no-breakout weeks near −0.015. A week is answered with an empty
   list only when that median is below −0.010 (measured: no-breakout weeks
   −0.013…−0.017, quiet weeks −0.006…+0.006). Top-candidate scores do not
   separate empty weeks, so no second score condition is used.
5. **Adaptive length.** 10 picks in viral weeks, 7 in normal weeks (or
   when at least 6 candidates score above 4.0), else 4 — because the DCG
   score punishes wrong picks more than it rewards extra correct ones
   when few games break out.

## Results (kit reference checker, 13 dev cases)

84/100: ex1 passes (4 pts); 10 of 12 practice snapshots pass at bar 0.4
(8 pts each). Fails: p01 (0.168) and p04 (0.371). Per-case scores:
ex1 1.000, p01 0.168, p02 0.586, p03 0.637, p04 0.371, p05 0.442,
p06 0.445, p07 0.683, p08 0.797, p09 0.722, p10 1.000, p11 1.000,
p12 1.000. Leave-one-snapshot-out: the same 84/100 — the score has no
per-week fitted parameters, and in every 11-week fold the empirical rules
still hold (0 breakouts older than 90 days, 0 with last-3-day mean above
1,500, empty-gate gap intact). Determinism: 13/13 cases byte-identical
across 2 runs. Runtime: 0.04–0.29 s per case (cap 2 s).

## Known weaknesses

- p01 (quiet, 2 breakouts) scores 0.168: its second breakout is a 3-day-old
  launch whose 3 days decline (1195, 954, 810) — indistinguishable from
  other young launches that do not break out.
- p04 (normal, 5 breakouts) scores 0.371, just under the 0.4 bar: one
  breakout is flat at the snapshot (~70 visits/day) and rises only after
  it — nothing in the snapshot shows it.
- The empty-week gate rests on a single statistic (median slope) with a
  measured gap of about 0.007 between the closest empty and quiet weeks;
  a hidden quiet week drifting slightly more negative could be emptied
  wrongly, and a hidden empty week drifting less negative could be missed.
- The last-3-day-mean cap (1,500) and the age cap (90 days) are hard
  empirical cutoffs from 12 practice weeks; a hidden breakout beyond
  either would be excluded (with a relaxed fallback only when fewer than
  2 candidates pass at all).

## Files

- `main.py` — the entry (Python 3 stdlib only).
- `LICENSE` — MIT.
- `.makefun/freshness.json` — drand anchor from `makefun init`.

## Run locally

```sh
python3 main.py <input-file> <output-file>
```

With no arguments it reads the single `/input/<id>.in` file and writes
`/output/<id>.out`, as the grader does.
