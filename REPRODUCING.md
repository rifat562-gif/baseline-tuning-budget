# Supplementary material

Code and result files for the tuning-budget study. Every number in the paper
is regenerated from the files in `results/` by the commands below. No figure
or table value is entered by hand.

## Layout

    src/        all code
    results/    every result file the paper's tables are built from
    README.md   this file

## Regenerating the tables

From inside `src/`:

    python make_tables.py

This writes `paper/tables.tex` with all five tables and
`results/table_summary.json` with the aggregate figures quoted in the text. It
reads only the JSON and NPZ files in `results/` and runs in seconds.

Every aggregate quoted in the running text is in `table_summary.json`, under
the same names: the anomaly counts at the 1% threshold and the raw counts
beside them, the median and worst seed requirements per plant, the win counts
and median ratios at each baseline effort level, and the two comparisons that
are not significant at the 5% level.

## The two post-hoc analyses

    python search_risk.py
    python check_selection.py

Neither reruns an experiment. Both replay selection against the cached
per-seed scores: `search_risk.py` measures how often a larger search returns
a worse baseline than a smaller one over resampled tuning sets, and
`check_selection.py` validates the post-selection check. They write
`results/search_risk.json` and `results/selection_check.json`, and Table III
needs the first of them.

## Varying the regulator

    python regulator_sweep.py --presets regime_hard clean drift_low --r-values 0.1 1.0

Everything else in this study holds the LQR weights fixed at `q=5e3`,
`r=1e-2`, so that the search varies the estimator alone. This script re-runs
the whole budget protocol at other control weights on the servo and writes
`results/regulator_sweep.json`, which Table VI reports. It is the only script
here that scores episodes rather than replaying the cache, so it is the slow
one: about 22 minutes per condition per weight, around 45 minutes for the
command above, because `r=1e-2` is read from `score_cache.npz` instead of
being rescored. It is resumable, caching each grid in
`results/regulator_cache.npz` as it goes.

Two findings come out of it. A larger control weight gives a better baseline
on all three conditions tested, by 3.6% to 22.1%, so the best obtainable
baselines reported in the paper are conservative. And exhaustive search still
loses to a smaller search at `r=1e-2` and again at `r=1` on `regime_hard`,
though not at `r=1e-1`, so the central result is not an artefact of the fixed
regulator, but how often it appears does depend on the regulator.

The budgets below 448 here are means over 4000 resampled draws of the
configuration set, not the five draws `tune_budget.py` uses for Table II.
Resampling a cached grid costs nothing, and five draws of a quantity this
noisy cannot support a comparison across weights. The `r=1e-2` column is
therefore a more precise estimate of what Table II reports, not a separate
measurement: it gives 5.9% and 40.3% where five draws give 6.3% and 31.7%.

## A metric that was wrong, and is now fixed

`metrics()` in `evaluate.py` used to take its saturation count from the
plant's own flag, which it raises when the command it receives exceeds the
actuator limit. For every controller in this study that flag is always
False, because each one calls `saturate()` before returning `u`, so the
plant only ever sees a command already inside the limit. The recorded
`saturation_steps` was therefore zero on every run of every configuration,
while the input in fact sits on the rail for most of a typical episode.

`saturation_steps` now counts steps where the applied input is at the limit,
and the plant's original flag is still returned separately as
`command_over_limit`. No result in the paper changed: saturation was recorded
but never scored on, and no table or figure read it.

## Regenerating the figures

    python make_figures2.py

This writes the three figure PDFs to `paper/`. Like the tables, it reads only
`results/` and takes seconds.

## A naming difference between the paper and the code

The three additive-noise conditions are called `noise_low`, `noise_med` and
`noise_high` in the paper, and the switching condition is `regime_noise`. In
the code and in every file under `results/` the same four conditions carry
the keys `drift_low`, `drift_med`, `drift_high` and `regime_drift`. The code
name is historical and inaccurate: the corruption is zero-mean Gaussian noise
with no bias term. The keys were left alone because renaming them would
invalidate the cached score files, which are the thing a reviewer most wants
to be able to check. The mapping is the `DISPLAY` dictionary at the top of
`make_tables.py` and `make_figures2.py`; nothing else in the pipeline depends
on it.

## Regenerating the result files

Each table traces to one command. Runtimes are from a desktop CPU and are
approximate.

| Produces | Command | Time |
|---|---|---|
| `condition_calibration.json` (Table I) | `python calibrate_conditions.py --seeds 10` | ~10 min |
| `budget_tuning.json` (Table II) | `python tune_budget.py --draws 5` | ~15 h |
| `budget_tuning_twomass.json` (Table II) | `python tune_budget.py --plant twomass --draws 5` | ~15 h |
| `score_cache*.npz` | `python score_cache.py [--plant twomass] --presets <condition>` | 1 to 4.5 h per condition |
| `tuning_seed_sweep*.json` (Table III) | `python analyze_tuning_seeds.py [--plant twomass]` | seconds, reads the cache |
| `rl_study.json` (Table IV) | `python run_rl_study.py` | ~50 h |
| `adaptive_best.json` | `python adaptive_for_budget.py --plant servo` and `--plant twomass` | ~2 h |
| `sac_budget_check.json` (Table V) | `python train_rl2.py --plant servo --algo sac --preset drift_high --seeds 5 --steps 1000000 --tag 1m` then `python compare_sac_budget.py --plant servo --preset drift_high --tag 1m` | ~58 h |

To re-score trained policies without retraining:

    python run_rl_study.py --score-only

## Trained policies

The 150 policy checkpoints total 352 MB and are not included here. They are
reproducible from `train_rl2.py` using the seed indices recorded in
`rl_study.json`; the full set is roughly 200 hours of CPU training. The
`--score-only` path above reproduces every number in Table IV from
checkpoints, and the checkpoints themselves are available from the authors on
request.

## Seed protocol

Baseline configuration selection uses tuning seeds 100 to 107. All reported
scores use evaluation seeds 0 to 19. The two sets never overlap. Policy
checkpoints are selected on episodes drawn from seeds offset by 500 from the
training seeds, so no retained policy is chosen on episodes it trained on.

## Requirements

Python 3.11 or later, with `numpy`, `scipy`, `stable-baselines3`,
`sb3-contrib` and `gymnasium`.
