# AI index: Learning from mixtures of real data and earlier estimates

This is a machine-readable guide to the release. The research, code and text were produced with AI
assistance and checked internally. The work is not peer reviewed and not formalised in a proof assistant.

## Files

- [manuscript.pdf](manuscript.pdf): the paper, 24 pages. Its LaTeX source is [manuscript.tex](manuscript.tex).
- [README.md](README.md): overview and replay instructions.
- [code/run_all.sh](code/run_all.sh): runs every script single-threaded and redraws the figures (about 20 s).
- [code/schedule.py](code/schedule.py): least-load schedule with exact rational prefix checks, and the
  Jensen factors of Section 10.
- [code/binary.py](code/binary.py): exact bounds for the finite binary comparison and their sensitivity to
  alpha.
- [code/replay_lp.py](code/replay_lp.py): estimator-increment checks, the schedule linear programme and
  five exact primal/dual certificates.
- [code/rule_of_thumb.py](code/rule_of_thumb.py): exact solver for the effective sample size S_t of
  Proposition 13, and the data for Figure 3.
- [code/verify_independent.py](code/verify_independent.py): separately written checks of the least-load
  inequality, a Monte Carlo simulation of released estimates, the Section 10 numbers, the constants of
  Theorem 2, and the certificates.
- [code/make_figures.py](code/make_figures.py): draws [figures/fig1-schedule.pdf](figures/fig1-schedule.pdf),
  [figures/fig2-exponents.pdf](figures/fig2-exponents.pdf) and
  [figures/fig3-rule-of-thumb.pdf](figures/fig3-rule-of-thumb.pdf).
- [results/](results/): logs written by the scripts, and [results/rule_of_thumb.csv](results/rule_of_thumb.csv).
- [LICENSE-CC0.txt](LICENSE-CC0.txt) covers the text, results and figures.
- [LICENSE-MIT.txt](LICENSE-MIT.txt) covers the code.

## Claims and where they are

| Claim | Location | Evidence |
|---|---|---|
| Capped scalar criterion for simultaneous targets, latest release; constants 1/2048 and 8/kappa | Theorem 1, Sections 2.1 and 3 | Proof; exact prefix checks; simulation (max risk/target 1.99 against bound 8) |
| Policy-to-schedule reduction for general known mixtures; constants 4144 (squared loss), 224 (total variation) and 3 | Theorem 2, Section 4 | Proof; constants recomputed |
| For a fixed schedule, terminal risk is of the order of the expected reciprocal information | Theorem 3, Section 5 | Proof |
| Sharp simultaneous rates for windows; exponent 3/4 in the example of Kanabar and Gastpar | Theorem 8, Appendix A.1 | Proof |
| Uniform replay: consistency criterion, baseline, exponent 5/8 | Theorem 9, Proposition 10, Corollary 11 | Proof |
| Balanced mixture: exact iterated-logarithm test | Theorem 12, Appendix A.2 | Proof |
| Effective-sample-size rule of thumb S_t | Proposition 13, Section 8, Figure 3 | Proof; exact check that the criterion equals one |
| Run-wise behaviour; limit set [0, 1/2]; strong consistency criterion | Theorem 14, Corollary 15, Theorem 16 | Proof |
| Finite comparison: independent masks have at least 2.06556 times the worst risk at alpha = 1/1000; undetermined at 1/5000 | Section 10 | Exact rational computation |

## Scope

- Known mixing proportions are required (Remark 5).
- The source is fixed and categorical.
- Masks are deliberately uninformative releases.
- The results are not empirical claims about neural models.

## Release

- Version 0.1.0-candidate, 14 December 2026. DOI https://doi.org/10.5281/zenodo.25213559 (concept DOI
  https://doi.org/10.5281/zenodo.25213558). Repository https://github.com/ipitchford/mixtures-of-real-data-and-earlier-estimates.
- [REPLAY_RECEIPT.md](REPLAY_RECEIPT.md): the release replay from a fresh extraction and its negative controls.
- [ENVIRONMENT.txt](ENVIRONMENT.txt): interpreter, packages and threads of that replay.
- [RESEARCH_GATES.json](RESEARCH_GATES.json): contribution map with dated searches, sources read, limitation triage.
- [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json): citation and archive metadata.
- [.github/workflows/verify.yml](.github/workflows/verify.yml): continuous integration on Linux (replay, output
  comparison with a declared tolerance of one unit in the last printed digit for numeric fields, negative controls).
- [SHA256SUMS](SHA256SUMS): checksums of every file.
