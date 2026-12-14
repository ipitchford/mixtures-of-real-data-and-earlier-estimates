# Learning from mixtures of real data and earlier estimates

Anonymous, 14 December 2026.

Version 0.1.0-candidate (unrefereed). DOI: https://doi.org/10.5281/zenodo.25213559 (this version);
https://doi.org/10.5281/zenodo.25213558 (all versions). Repository: https://github.com/ipitchford/mixtures-of-real-data-and-earlier-estimates.

## What this is about

Models are increasingly trained on data that contain outputs of earlier models. This work studies the
simplest exact version of that situation. A learner estimates an unknown distribution on k categories in
generations, publishes an estimate after each batch, and later batches mix fresh draws from the true
distribution with synthetic draws from earlier published estimates in known proportions.

The model and the masking device come from Kanabar and Gastpar (IEEE Trans. Inf. Theory 72(3), 2026,
https://doi.org/10.1109/TIT.2025.3649611; arXiv:2608.31091, https://doi.org/10.48550/arXiv.2608.31091).
A mask means publishing a point mass instead of the estimate, so that the next batch's synthetic draws are
recognisable.

## Main results in words

- **Latest release (Theorem 1).** Synthetic draws come from the latest estimate. A sequence of risk targets
  can be met at every generation by one policy exactly when a scalar inequality holds at each time. In it,
  each batch's extra information from masks is capped at the precision being sought. The constants are
  explicit: 1/2048 for the lower bound and 8/kappa for the attaining policy.
- **How to attain it.** A least-load schedule spreads masks evenly over runs, so that every run gets its
  bonus. Tossing masks independently leaves some runs with no bonus at all.
- **General mixtures (Theorems 2 and 3).** Every policy can be converted into a random mask schedule with
  comparable risks, and conversely. For a fixed schedule, the expected reciprocal information is the true
  order of the risk.
- **Rates and replay (Theorems 8 to 12).** In the example of Kanabar and Gastpar, the faster exponent 3/4
  can be attained at every generation with the latest release. With uniform replay of all earlier releases
  the best exponent is 5/8. A balanced historical mixture allows consistency only on iterated-logarithm
  scales.
- **Single runs (Theorems 14 to 16).** Consider a balanced historical mixture with a fair binary source.
  Every rule that is consistent in probability has a running average error whose limit points almost
  surely fill [0, 1/2].
- **Rule of thumb (Proposition 13, new).** Without provenance labels, a batch of n draws of which f are
  fresh is worth about f^2/n real observations. With labels it is worth about f. Designed masks add little
  unless each generation is worth less than about one observation.

## Status

- This is AI-assisted research. The proofs and code were checked internally, including an independent
  adversarial proof audit and separately written verification code.
- It has not been peer reviewed. Nothing is formalised in a proof assistant.
- The constants are large artefacts of the proofs.
- The model assumes known mixing proportions and a fixed categorical source. It makes no empirical claim
  about neural models.

## Contents

- `manuscript.pdf`, `manuscript.tex`: the paper (24 pages). It needs the three figures in `figures/` to compile.
- `code/`: Python scripts (MIT licence).
  - `schedule.py`: the least-load schedule with exact rational checks.
  - `binary.py`: the finite binary comparison, computed exactly.
  - `replay_lp.py`: estimator checks, the schedule linear programme and exact certificates.
  - `rule_of_thumb.py`: solves the effective-sample-size equation exactly.
  - `verify_independent.py`: separately written checks and a Monte Carlo simulation of released estimates.
  - `make_figures.py`: draws the figures.
  - `run_all.sh`: runs everything.
- `results/`: the logs and data written by the scripts.
- `figures/`: the three figures used in the paper.
- Release records: `CITATION.cff`, `.zenodo.json`, `RESEARCH_GATES.json` (prior-art and limitation record),
  `REPLAY_RECEIPT.md` (the release replay), `ENVIRONMENT.txt` and `.github/workflows/verify.yml` (continuous
  integration on Linux). `SHA256SUMS` lists every file.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). The first run downloads Python 3.12, NumPy 2.3.5, SciPy 1.17.0
and matplotlib 3.10.7.

```
cd code
sh run_all.sh
```

This rewrites `results/` and `figures/`. It runs single-threaded in about 20 seconds once the packages are
cached, and the outputs are byte-identical between runs. All checks are assertions, and the scripts refuse
to run under `python -O`.

Continuous integration on Linux reruns `run_all.sh` and compares every regenerated file in `results/` with the
recorded one: exactly, or for a numeric field within one unit in the last printed digit (declared in
`.github/workflows/verify.yml`). The logs contain no timing lines. The figures are not compared on Linux, because
PDF bytes depend on the platform; the release replay on macOS regenerated them byte for byte.

## Licences

- Text, results and figures: CC0-1.0 (`LICENSE-CC0.txt`).
- Code: MIT (`LICENSE-MIT.txt`).
