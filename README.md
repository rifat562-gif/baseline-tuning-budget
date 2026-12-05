# Baseline Tuning Budget Determines the Reported Advantage of Learned Control under Corrupted Feedback

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24740635.svg)](https://doi.org/10.5281/zenodo.24740635)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code and cached results for a study of what happens to a learned controller's
reported advantage when the classical baseline it is compared against is given
more tuning effort.

Rifat Ahmed, Kazi Naimur Rahman. Under review at the *Journal of the Franklin
Institute*.

**The citable archive is [doi:10.5281/zenodo.24740635](https://doi.org/10.5281/zenodo.24740635).**
That deposit is what the paper points to and what to cite. This repository holds
the same files in browsable form.

## What the study found

Comparisons between learned and classical controllers describe the method in
detail and the baseline in a line. We treated the effort spent tuning that
baseline as an experimental variable, on two simulated plants under packet
loss, delay and measurement noise.

- Moving an LQG baseline from a textbook default to a searched configuration
  takes a recurrent policy from winning 9 of 12 cells to winning 1 of 12. The
  policies do not change. Only the effort spent on their opponent does.
- Tuning harder is not a safe remedy. Replaying selection over resampled tuning
  sets, exhaustive search over all 448 configurations returns a *worse* baseline
  than a smaller search on 21% to 39% of draws on one plant, and 0% to 8% on the
  other. Searching harder is not worse on average. It is higher variance, and an
  author gets one draw.
- The cause is a configuration whose intermittent failure eight selection seeds
  cannot see. On the worst condition the search picks a filter with the best
  tuning mean of all 448 and a held-out rank of 261st.
- The risk tracks how many seeds a condition needs before selection generalises,
  which ranges from 2 to 32 against a protocol that used 8 throughout.
- A post-selection check costing one configuration flags 86% to 93% of the
  selections it questions.

## Layout

```
src/        all code
results/    every result file the paper's tables are built from
```

`results/` includes the per-configuration, per-seed score caches
(`score_cache*.npz`), which is what makes the selection analyses possible
without rerunning anything.

## Quick start

```bash
pip install numpy scipy matplotlib
cd src
python make_tables.py
```

That regenerates every table in the paper from the cached results, in seconds.
No simulation and no training is rerun. `make_figures2.py` does the same for the
three figures.

The two post-hoc analyses, which replay selection against the caches:

```bash
python search_risk.py      # how often a larger search returns a worse baseline
python check_selection.py  # validates the post-selection check
```

Retraining the learned controllers needs the reinforcement learning
dependencies in `requirements.txt` and takes considerably longer. Nothing in the
paper requires it.

See [REPRODUCING.md](REPRODUCING.md) for the full command list, what each script
writes, and the naming note below.

## One naming note

The scripts and cached files use the key `drift` for the conditions the paper
calls `noise_*`, and `regime_drift` for `regime_noise`. The table-generating
script carries the mapping.

## Trained checkpoints

Policy checkpoints total 352 MB and are not in this repository. They are
reproducible from the released code and the seed indices recorded with the
results, and are available from the corresponding author on request.

## Citation

Cite the paper if it is useful to you. Until it has a journal DOI, cite the
archive:

```bibtex
@misc{ahmed2026baseline,
  author       = {Ahmed, Rifat and Rahman, Kazi Naimur},
  title        = {Baseline tuning budget determines the reported advantage of
                  learned control under corrupted feedback: code and cached
                  per-configuration, per-seed score data},
  howpublished = {Zenodo},
  year         = {2026},
  doi          = {10.5281/zenodo.24740635}
}
```

## License

MIT, see [LICENSE](LICENSE). Contact: rifata562@gmail.com
