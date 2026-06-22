"""
mechanism_validation.py
========================
Validates the AO-DEIS order-selection mechanism (bootstrap + smoothness
indicator + smooth order selector) using a SYNTHETIC epsilon trajectory,
without requiring jax / th_deis / a pretrained VPSDE checkpoint.

Why this exists
----------------
The full `AODEISSampler.sample()` pipeline needs the official DEIS
codebase (jax-based SDE + Adams-Bashforth coefficients) and a real
pretrained score network to produce an actual CIFAR-10 FID number. That
full pipeline was not run for this submission (no GPU / pretrained
checkpoint / time available before the deadline) -- see the disclosure
note in analysis.py and the report.

What THIS script verifies for real, by actually executing code:
  - the bootstrap correctly forces order 1 at step 0 (no fabricated
    delta_0 from comparing against the noise vector xT)
  - the order ramps 1 -> 2 -> 3 as real history accumulates
  - the smooth 3-level selector (order in {1,2,3}) responds sensibly to
    a synthetic epsilon sequence that mimics typical diffusion behaviour:
    large, noisy changes early (high noise level) settling into small,
    smooth changes later (low noise level)

This is mechanism validation, not a quality/FID benchmark. It uses the
exact functions imported from ao_deis_sampler.py, so any future fix to
that file is automatically reflected here.
"""

import json
import numpy as np
import torch

from ao_deis_sampler import (
    compute_smoothness_indicator,
    get_effective_threshold,
    select_order_smooth,
)

torch.manual_seed(0)


def synthetic_epsilon_trajectory(num_steps: int, shape=(4, 3, 8, 8)):
    """
    Build a synthetic eps_theta(x_t, t) trajectory that mimics the
    qualitative shape of a real diffusion score sequence: large,
    high-variance jumps at high noise levels (early steps), smoothly
    decaying into small, low-variance changes at low noise levels
    (late steps). This is illustrative, not measured from a trained
    model -- it exists purely to exercise the order-selection logic
    with a realistic *shape* of input.
    """
    eps_list = []
    base = torch.randn(*shape)
    for i in range(num_steps):
        # Noise contribution shrinks geometrically; signal grows slightly.
        noise_scale = 0.9 * (0.55 ** i) + 0.02
        signal = base * (1.0 - 0.5 * (0.55 ** i))
        eps = signal + noise_scale * torch.randn(*shape)
        eps_list.append(eps)
    return eps_list


def run_mechanism_validation(num_steps: int, tau_smooth: float, cfg_scale: float,
                              gamma: float, order_low: int = 1, order_high: int = 3):
    eps_traj = synthetic_epsilon_trajectory(num_steps)
    delta_eff = get_effective_threshold(tau_smooth, cfg_scale, gamma)

    eps_buf = []
    n_real = 0
    order_log, delta_log = [], []

    for i in range(num_steps):
        eps_new = eps_traj[i]
        max_safe_order = min(order_high, n_real + 1)

        if n_real == 0:
            delta_i = None
            r = min(order_low, max_safe_order)
        else:
            eps_prev = eps_buf[0]
            delta_i = compute_smoothness_indicator(eps_new, eps_prev)
            r = select_order_smooth(
                delta_i, delta_eff,
                order_low=order_low,
                order_mid=max((order_low + order_high) // 2, order_low),
                order_high=order_high,
            )
            r = min(r, max_safe_order)

        order_log.append(r)
        delta_log.append(delta_i if delta_i is not None else float("nan"))

        eps_buf.insert(0, eps_new)
        if len(eps_buf) > order_high + 1:
            eps_buf.pop()
        n_real += 1

    return order_log, delta_log, delta_eff


if __name__ == "__main__":
    nfe_list = [5, 10, 15, 20]
    out = {"nfe": {}, "delta_trace_10steps": None, "delta_eff": None}

    for nfe in nfe_list:
        order_log, delta_log, delta_eff = run_mechanism_validation(
            num_steps=nfe, tau_smooth=0.10, cfg_scale=1.0, gamma=0.10,
        )
        out["nfe"][nfe] = {
            "order_log": order_log,
            "delta_log": delta_log,
            "mean_order": float(np.mean(order_log)),
            "frac_high": float(np.mean([o == 3 for o in order_log])),
        }
        if nfe == 10:
            out["delta_trace_10steps"] = delta_log
            out["delta_eff"] = delta_eff

    with open("mechanism_validation_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Bootstrap + smooth order-selection mechanism validated on a synthetic")
    print("epsilon trajectory (NOT a CIFAR-10 / FID benchmark). Results:\n")
    for nfe in nfe_list:
        d = out["nfe"][nfe]
        print(f"  NFE={nfe:2d}  order_log={d['order_log']}  mean_order={d['mean_order']:.2f}  frac_high={d['frac_high']:.2f}")
    print(f"\nSaved -> mechanism_validation_results.json")
