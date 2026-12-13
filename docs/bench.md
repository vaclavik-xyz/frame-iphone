# The overlay benchmark

`tools/bench.py` replays the takes in `bench/takes.json` through the live loop (tracker,
One Euro filter, prediction, live's timing) and scores how often the drawn phone pose
misses the real one: the design is `docs/superpowers/specs/2026-12-13-bench-design.md`.
Run it on the Frame, where the recordings are, with nothing else running (no live
overlay, no recording):

```sh
.venv/bin/python tools/bench.py --set net=models/screen.onnx --set lit=false --set live.hold=0.8 --out ~/frame-iphone-bench/x.json
.venv/bin/python tools/bench_compare.py A.json B.json
```

**Miss**: the phone is in view and the drawn pose is not shown, or its corners are more than
`miss_mm` (4 mm, unverified) from the truth at display time (`display_ms` 20 ms after the
render tick, unverified). The score is the miss rate in percent plus ten times the false
rate (no negative takes yet). `tools/live_score.py` scores a live session's own logs the
same way (`fip.live --pose-log --render-log`, docs/live-test.md).

**A bias to keep in mind**: the truth is the lit-quad detector's sure poses (anchors) and
interpolations between them (tools/nn_labels.py). Where the screen is dark there is no
truth, and the network's corners, which sit a little differently from the lit-quad
detector's, are measured against the lit-quad detector's.

## First run (2026-12-13 night, network v4)

Takes: real-content (all, never trained on), flash sets >= 1100, inhand-desk sets >= 300;
recorded at 15 sets a second (live: 30). Results in `~/frame-iphone-bench/` on the Frame.

| variant | score (miss %) | corner error median / p90 (mm) | shown (in view) | step ms | capture to result ms |
|---|---|---|---|---|---|
| network alone, hold 0.8 s (live test 4's setup) | 25.3 | 2.8-5.5 / 6-87 | 99.7-100% | 37-48 | 48-55 |
| lit-quad alone, hold 0.4 s (the default before) | 22.8 | 1.9-3.0 / 5-83 | 66-97% | 62-82 | 82-124 |
| both | 24.2 | 2.0-5.0 / 5-83 | 73-99% | 94-116 | 136-163 |

Per take: in-hand-desk misses 28% with the network against 14% with the lit-quad
detector, all of it corner error over 4 mm (the network's median 2.8 mm against 1.9 mm);
the flash take's tail loses half its ticks with the lit-quad detector (shown 66%), none
with the network. The network keeps the overlay up and halves the latency; its misses
are precision, measured against the lit-quad detector's own corners (the bias above).

### First tuning (same night, network alone, hold 0.8 s)

| change | score |
|---|---|
| none (lead 0, beta 10) | 25.30 |
| lead 20 / 40 / 60 ms | 25.40 / 26.36 / 26.36 |
| filter beta 3 / 30 | 26.31 / 24.70 |

All within about one point, and the runs' own step times differed by 6 ms median between
them (measured timing), so these differences are about the size of the noise: run
repeats, or `--step-ms` for a deterministic comparison, before trusting a point. More
prediction does not help. What the misses are made of: corner error over 4 mm on shown
ticks; the lever is the detection's corners (and the truth's bias towards the lit-quad
detector's corners), not the filter.
