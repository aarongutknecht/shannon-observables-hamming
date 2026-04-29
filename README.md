# Shannon Observables Hamming

Analytical reproduction code for the Hamming (7,4) binary symmetric channel example from the Shannon observables paper. The script evaluates the Appendix A formulas over the paper's channel error grid and regenerates the two analytical plots from Figure 2: average redundancy and vulnerability, and the underlying mutual-information terms.

## Citation / paper link

This repository accompanies the manuscript **"Shannon observables: A scalable approach to information decomposition"**.

The available arXiv preprint uses the earlier title **"Shannon invariants: A scalable approach to information decomposition"**. 

Please cite the arXiv preprint as:

```bibtex
@misc{gutknecht2025shannoninvariantsscalableapproach,
  title={Shannon invariants: A scalable approach to information decomposition},
  author={Aaron J. Gutknecht and Fernando E. Rosas and David A. Ehrlich
          and Abdullah Makkeh and Pedro A. M. Mediano and Michael Wibral},
  year={2025},
  eprint={2504.15779},
  archivePrefix={arXiv},
  primaryClass={cs.IT},
  url={https://arxiv.org/abs/2504.15779}
}
```

## Requirements

Python 3.10 or newer is recommended; the release was tested with Python 3.13.9 on Linux. The code uses only:

- NumPy
- Matplotlib

The analysis takes no input data; it evaluates analytical expressions.

## Installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Typical install time on a normal desktop computer is <1 minute, depending on network speed and package cache state.

## Usage

Run:

```bash
python hamming_analysis.py
```

Expected output:

- `figures/figure_invariants_rv_eps_leq_0p5.pdf`
- `figures/figure_invariants_rv_eps_leq_0p5.svg`
- `figures/figure_all_mi_terms_eps_leq_0p5.pdf`
- `figures/figure_all_mi_terms_eps_leq_0p5.svg`

Expected runtime is a few seconds. The epsilon grid runs from `0` to `0.5` with step size `0.005`, matching the paper figure. At `epsilon = 0.5`, the joint mutual information is zero, so the normalized observables `r_bar` and `v_bar` are undefined; the script records them as `NaN` and Matplotlib omits that endpoint from the redundancy/vulnerability plot.

## License

MIT -- see `LICENSE`.
