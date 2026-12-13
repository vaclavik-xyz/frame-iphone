# Benchmark: how far the drawn screen is from the real phone

Approved approach (the user, 2026-12-13): A (offline simulator with one score) as the core,
B (the same measure from live sessions) as a check; C (ground truth from an ARKit app on
the iPhone) later if needed. Implementation by Gemini 4 Neon subagents (the user's call).

## Why

In the headset the real iPhone still peeks out from under the drawn screen when the phone
or the head moves. Tuning by feel is slow and not repeatable. Every change (the detector
network, tracker parameters, the One Euro filter, prediction lead, time shift, speed) must
be measurable with one number from fixed data, fast enough to run many variants, also by
an automatic search.

## Goals

- One command that replays a fixed set of recordings through the whole live pipeline
  (detection, tracker, filter, prediction, the live loop's timing) and reports:
  the **miss rate** (the main score) and its parts.
- Parameter overrides from the command line, so a script can search over them.
- Results as JSON, comparable between runs (a compare tool).
- The same measure computed from a live session's own logs (B).

## Non-goals

- Tuning the camera time shift: truth and tracker both use the recording's head poses at
  shift 0, so the benchmark would always prefer 0 (tools/time_shift.py stays the tool for
  it; recordings have no shift option).

- Ground truth independent of the cameras (ARKit app: approach C, later).
- Calibration (extrinsics, lens) errors: truth and tracker share the same head poses and
  calibration, so the benchmark cannot see them. The head-turn wander of live test 1 stays
  a separate problem (docs/measurements.md).
- The compositor's own latency: a parameter (`display_ms`), not measured.

## Anti-goals

- A score that improves while the headset gets worse: e.g. hiding the overlay more often
  must not look better (not shown counts as a miss), and benchmark takes must never be in
  the network's training data.
- Non-reproducible numbers: the same code and parameters on the same takes give the same
  score within a stated noise (timing is measured, so state it).

## Definitions

**Truth** T(t): the phone's world pose at time t, from a take's `labels.jsonl`
(tools/nn_labels.py: `t_ns`, `world` 4x4, `scale`, `vis`). Between two labelled sets at
most `truth_gap` = 0.15 s apart it is interpolated (`fip.geom.interp_pose`); elsewhere
there is no truth and the time is left out of the error statistics. The phone is **in
view** at t when the nearest label within `truth_gap` has `vis` "in" for at least one side
camera.

**Drawn pose** D (the integrator's call): the filter's predicted pose of the detected
outline (`filter.predict(t + lead)`), not the overlay matrix live builds from it
(`fip.display.overlay_matrix` with the island-anchored offset and the display's size).
That offset is a constant, set separately (`island_from_top`, `nudge`); in the benchmark it
would be a fixed bias of a few mm on every tick and drown what is being tuned. The render
log of part B records both.

**Corner error** between a drawn pose D and the truth T: the mean distance (mm) of the four
outline corners `fip.pose.model_corners(size)` (size = DEFAULT_SIZE x the take's label
scale) transformed by each, taking the smaller of D and D turned 180 deg about its normal
(the label's top end is not reliable in flash takes). Whether the top is right is a
separate number, reported only for takes whose labels come from the tracker (not
`--flash` labels).

**Simulated live loop** (mirrors `fip/live.py`):
- Each recorded set becomes available at its capture time + `arrival_ms` (default 10,
  unverified).
- The tracker thread: a virtual clock; it takes the newest available set newer than the
  last one it processed (live's `FtCamdSource.sets()` skips to the newest frames), runs
  `PhoneTracker.step`, and the clock advances by the step's measured wall time x
  `step_scale` (default 1.0; live steps were measured slower than offline ones, e.g. 38 ms
  median in live test 3: the benchmark reports its own step times so the two can be
  compared and `step_scale` set from that), or a fixed `--step-ms` for deterministic runs.
  Sets arrive at the recording's rate (20 a second in the benchmark takes, 30 live): a
  known difference, stated in the results. Its result updates `PoseFilter` with the capture
  time, as live does, at the moment the step ends.
- The render loop: ticks every 1/90 s; at tick t it uses only results finished by t:
  `filter.predict(t + lead)`, shown under live's rules (`hold`; no hands input).
- What the wearer sees at tick t appears at t + `display_ms` (default 20, unverified):
  the error is the corner error between the drawn pose and T(t + display_ms).

**Miss** (per tick, among ticks where the phone is in view and truth exists): not shown,
or shown with corner error over `miss_mm` (default 4 mm, unverified: roughly when a strip
of the real phone shows). **False**: shown while the phone is known to be out of view.

Truth comes from the lit-quad detector, so it is missing exactly where that detector fails
(dark content, fast moves): a variant that hides there would not be punished. Therefore
(the integrator's call): `bench/takes.json` may mark ranges of a take as **in view
throughout** (checked by eye on overlay sheets); in those, a tick that is not shown counts
as a miss even without truth (its error just can't be measured), and the not-shown ticks
without truth are also reported on their own. Flash takes have truth through their content
phases (interpolated), so they carry most of the error statistics.

**Negatives** (the integrator's call): ticks where the labels put the outline wholly off
both cameras (`vis` "out", from takes not trained on) count for False. The no-phone take
`20261212-171516-01-nophone` is not used: it shows the phone with a dark screen in some sets
(docs/measurements.md) and was in the network's training data. A dedicated negative take
(the room, no phone, head moving) is to be recorded by the user later.

**Score** = 100 x (misses / in-view ticks) over all positive takes pooled
+ 10 x 100 x (false ticks / known-out ticks) pooled. Lower is better.

Also reported per take and pooled: shown fraction, corner error median / p90 / p99 while
shown, the same while moving (truth speed > 0.15 m/s), top-end correctness where
reliable, tracker step ms median / p90, capture-to-result latency median / p90, number of
results.

## Benchmark set

`bench/takes.json`: name, recording directory on the Frame, role (`positive` |
`negative`), and an optional set range (`from_set`, `to_set`). Takes or parts never used
for training the network (docs/network.md records what was): today
`20261213-212441-real-content` (all), `20261213-212306-flash` sets >= 1100,
`20261213-161537-inhand-desk` sets >= 300 as positives. Each training run writes its takes
and set ranges to a manifest next to the model (`models/screen.json`; for v4 written after
the fact from the training command: data1's takes and the flash take's sets < 1100), and the
benchmark refuses a take or range a model's manifest says it was trained on.

## Parts

1. `fip/overlay_error.py` (written first, by the integrator): truth interpolation from
   labels, in-view, corner error with the flip, speed. Pure functions, unit tested.
2. `fip/bench.py` + `tools/bench.py`: the simulated loop and the metrics; the CLI takes
   `--takes bench/takes.json`, overrides `--set tracker.max_rms=0.005 --set
   filter.beta=5 --set live.lead=0.03 --set live.hold=0.4 --set net=models/screen.onnx
   --set lit=false --set display_ms=20 ...`, `--step-ms` (fixed step time),
   `--every N` (subsample sets for quick runs), `--out results.json`. Runs on the Frame,
   where the recordings are.
3. `tools/bench_compare.py A.json B.json`: the score and every part side by side.
4. Live (B): `fip.live --render-log FILE` writes every render tick (t_ns, shown, the
   drawn 4x4 world pose) and `tools/live_score.py`: the same metrics against truth made
   from that session's own tracker results (`--log` CSV with the full pose added), each
   interpolated using results on both sides (non-causal) within truth_gap. It sees
   latency, prediction and filter, not detection errors.

## Constraints

- On the Frame: nothing installed globally; the project venv only; never run the benchmark
  while a recording or a live test runs (CPU and the compositor; docs/measurements.md).
- Python 3.13/3.14, numpy, OpenCV only in `fip/` (no torch on the headset).
- Tests on the development machine without the Frame (synthetic sets, as tests/ do).
- Every number in the docs measured or marked unverified (the project's rule).

## Left to the builder

File layout inside the parts above, how overrides map onto constructor arguments, output
formatting, and test cases beyond the ones named in the plan.
