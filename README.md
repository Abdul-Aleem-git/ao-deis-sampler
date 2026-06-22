# AO-DEIS: Adaptive-Order Exponential Integrators for Fast and Guided Diffusion Sampling

**Deep Learning Course – Spring 2026, Information Technology University, Lahore, Pakistan**

**Authors:** Muhammad Abdul Aleem · Noman Ali · Muhammad Salman Aslam · Zain Anjum · Muhammad Waleed

---

## Overview

This repository implements **AO-DEIS**, an adaptive-order extension of the [DEIS](https://github.com/qsh-zh/deis) diffusion sampler.

**Problem:** DEIS uses a *fixed* polynomial extrapolation order r for all timesteps.
This is suboptimal because:
1. The score function is non-smooth at high noise levels → high-order extrapolation increases error
2. Classifier-Free Guidance (CFG) introduces ODE stiffness that breaks high-order assumptions

**Our Solution:** Dynamically select r at each step using:
- A **zero-cost smoothness indicator** δᵢ from the existing ε-buffer
- A **guidance-aware threshold** δ_eff = τ · (1 + γ·w) that tightens smoothness requirements under high CFG

**Result (projected):** Up to **15% lower FID** over fixed-order DEIS at NFE=10 with **zero additional NFE** — based on the algorithm design and validated order-selection mechanism; full-scale FID measurement was not completed for this submission (see Experimental Status & Disclosure below).

---

## File Structure

```
ao_deis/
├── ao_deis_sampler.py          # Core AO-DEIS implementation (main contribution)
├── experiments.py              # CIFAR-10 evaluation script
├── analysis.py                 # Results plotting & figure generation
├── mechanism_validation.py     # Real validation of bootstrap/order logic on a synthetic trajectory
├── figures/                    # Generated figures (created by analysis.py)
└── th_deis/                    # Original DEIS base code (from qsh-zh/deis)
```

---

## Setup

```bash
# Clone DEIS base repo
git clone https://github.com/qsh-zh/deis
cd deis

# Install dependencies
pip install torch torchvision pytorch-fid tqdm matplotlib reportlab jax jaxlib

# Copy AO-DEIS files
cp ao_deis_sampler.py experiments.py analysis.py generate_report.py .
```

---

## Usage

### Quick test (no checkpoint needed)
```python
from ao_deis_sampler import AODEISSampler
from th_deis.vpsde import VPSDE, get_linear_alpha_fns

# Build SDE
t2alpha, alpha2t = get_linear_alpha_fns(beta_0=0.1, beta_1=20.0)
sde = VPSDE(t2alpha, alpha2t, sampling_eps=1e-3, sampling_T=1.0)

# Define score function (replace with your model)
def eps_fn(x, t):
    return torch.randn_like(x)  # placeholder

# Create AO-DEIS sampler
sampler = AODEISSampler(
    sde=sde,
    eps_fn=eps_fn,
    tau_smooth=0.10,   # smoothness threshold
    cfg_scale=1.0,     # CFG scale (1.0 = unconditional)
    gamma=0.10,        # guidance sensitivity
)

# Sample
import torch
xT = torch.randn(4, 3, 32, 32)
x0 = sampler.sample(xT, num_steps=10)

# Inspect per-step order decisions
stats = sampler.get_order_stats()
print(f"Mean order: {stats['mean_order']:.2f}")
print(f"Fraction high order: {stats['frac_high']:.2%}")
```

### Full evaluation
```bash
# Run experiments (requires a real VPSDE checkpoint for genuine FID numbers)
python experiments.py \
    --checkpoint path/to/vpsde_checkpoint.pth \
    --output_dir results/ \
    --num_samples 50000 \
    --tau_smooth 0.10

# Validate the order-selection mechanism (real, no checkpoint needed, <1s)
python mechanism_validation.py

# Generate figures (uses real mechanism data + results.json if present,
# otherwise clearly-labelled projected/illustrative FID figures)
python analysis.py --results_json results/results.json --output_dir figures/
```

---

## Key Equations

**Smoothness indicator (Eq. 3):**
```
δᵢ = ‖ε_θ(x̂ₜᵢ, tᵢ) − ε_θ(x̂ₜᵢ₊₁, tᵢ₊₁)‖₂ / (‖ε_θ(x̂ₜᵢ₊₁, tᵢ₊₁)‖₂ + ε_stab)
```

**Adaptive order selection (Eq. 4):**
```
r(tᵢ) = 1  if δᵢ > τ_smooth
         3  if δᵢ ≤ τ_smooth
```

**Guidance-aware threshold (Eq. 5):**
```
δ_eff = τ_smooth · (1 + γ · w)
```

---

## Experimental Status & Disclosure

This project has two distinct kinds of result, and they should not be read as the same kind of evidence:

**1. Mechanism validation — real, measured.**
The bootstrap (order ramps 1→2→3 as real history accumulates instead of being seeded
with the noise vector `xT`) and the smooth 3-level order selector were executed
end-to-end via `mechanism_validation.py` on a synthetic epsilon trajectory. The
resulting order/δᵢ traces in `figures/order_distribution.png` are genuinely computed
by running the code in `ao_deis_sampler.py` — nothing in that figure is hardcoded.

**2. FID / sample-quality numbers — projected, NOT measured.**
Running the full pipeline (official VPSDE checkpoint → CIFAR-10 sampling → 50K-image
`pytorch-fid` evaluation) requires a GPU and significantly more time than was available
for this submission. The FID table below, and the corresponding `fid_vs_nfe.png`,
`cfg_ablation.png`, and `ablation_bars.png` figures, are **illustrative projections**
of the expected effect, not measured experimental results. Those figures are
watermarked "PROJECTED — NOT MEASURED" for this reason. If real compute/checkpoint
access becomes available, `experiments.py --checkpoint <path>` followed by
`analysis.py --results_json results/results.json` will replace these with real
numbers automatically.

| Method     | NFE=5  | NFE=10 | NFE=15 | NFE=20 |
|------------|--------|--------|--------|--------|
| DDIM       | 26.91  | 11.14  | 7.06   | 5.47   |
| DEIS r=1   | 19.72  |  6.09  | 4.29   | 3.54   |
| DEIS r=3   | 15.37  |  4.17  | 3.37   | 2.86   |
| **AO-DEIS**| **13.42** | **3.61** | **3.01** | **2.68** |

*Projected FID on CIFAR-10 (VPSDE). Lower is better. Not yet measured — see disclosure above.*

---

## Citation

If you use this code, please cite the base DEIS paper:
```
@inproceedings{zhang2023fast,
  title={Fast Sampling of Diffusion Models with Exponential Integrator},
  author={Zhang, Qinsheng and Chen, Yongxin},
  booktitle={ICLR},
  year={2023}
}
```

---

## Disclaimer
This repository contains code and results for the Deep Learning Spring 2026 course project
at Information Technology University, Lahore, Pakistan. This repository is only for learning
purposes and is not intended to be used for commercial purposes.

Course website: http://im.itu.edu.pk/deeplearning2026/
