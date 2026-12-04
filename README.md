# Undervisited Radar

A forecaster for make.fun's "Rank the Next Roblox Breakout" bounty: it
reads one snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 total visits most likely to pass 100,000
visits within the following 30 days.

## How it works

Each eligible game gets a breakout probability from a regularized
logistic model fitted on the 12 public practice snapshots. The model
reads the game's recent daily visits after removing one-day spikes, the
slope of its growth, how close it already is to 100,000 visits, its
favorites share and session length (staying power), and its age. A
week-level check measures the platform-wide drift from the established
games: in a week where everything is flat and weak, nothing breaks out,
and the only passing answer is an empty list, so the program outputs
one. Otherwise the number of picks (0-10) is chosen to maximize the
expected DCG-style score, simulated with a fixed-seed random draw, so
the output is byte-identical on every run.

## Run it

```sh
python3 main.py /input /output
```

Every `*.in` file in the input directory produces a same-named `*.out`
file in the output directory containing `{"ranked": [...]}`. Standard
library only, no network, deterministic, well inside the 2-second cap
(about 0.05 s per snapshot on this machine).

## Local validation

On the 12 public practice snapshots plus the worked example, the
program passes 11 of 13 at the 0.4 bar in-sample (leave-one-week-out
validation: 80 of 96 points). The two misses are the quietest week
(p01, two breakouts, both hard to see in the snapshot) and one normal
week (p06).
