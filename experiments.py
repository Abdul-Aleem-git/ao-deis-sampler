"""
experiments.py  –  AO-DEIS evaluation on CIFAR-10
====================================================
Compares Fixed-Order DEIS (r=1, r=3) against AO-DEIS across NFE ∈ {5, 10, 15, 20}.

Requirements
------------
    pip install torch torchvision pytorch-fid tqdm

Pre-trained VPSDE checkpoint (CIFAR-10, from Song et al. 2020):
    https://drive.google.com/file/d/1KHBp7zPHmKzc1SqXD8_6qJnJWjkdkBPS/view

Usage
-----
    python experiments.py --checkpoint path/to/checkpoint.pth --output_dir results/
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Any

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock score network for testing without a checkpoint
# ---------------------------------------------------------------------------

class MockScoreNet(torch.nn.Module):
    """Lightweight UNet-style mock for unit-testing the sampler."""
    def __init__(self, img_size: int = 32, channels: int = 3):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels + 1, 64, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(64, 64, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(64, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t_emb = t.view(B, 1, 1, 1).expand(B, 1, H, W)
        inp   = torch.cat([x, t_emb], dim=1)
        return self.conv(inp)


# ---------------------------------------------------------------------------
# VPSDE setup (linear schedule matching DDPM / Song et al. 2020)
# ---------------------------------------------------------------------------

def build_vpsde(device: str = "cpu"):
    """Build a continuous-time VPSDE with linear beta schedule."""
    try:
        import jax.numpy as jnp
        from th_deis.vpsde import VPSDE, get_linear_alpha_fns
    except ImportError:
        raise ImportError(
            "th_deis not found. Ensure the DEIS repository is in your PYTHONPATH.\n"
            "Clone from https://github.com/qsh-zh/deis"
        )

    beta_0, beta_1 = 0.1, 20.0
    t2alpha_fn, alpha2t_fn = get_linear_alpha_fns(beta_0, beta_1)
    sde = VPSDE(
        t2alpha_fn=t2alpha_fn,
        alpha2t_fn=alpha2t_fn,
        sampling_eps=1e-3,
        sampling_T=1.0,
    )
    return sde


# ---------------------------------------------------------------------------
# FID helper (requires pytorch-fid)
# ---------------------------------------------------------------------------

def compute_fid(
    real_stats_path: str,
    generated_dir: str,
    device: str = "cuda",
) -> float:
    """Compute FID between pre-computed real statistics and generated images."""
    try:
        from pytorch_fid import fid_score
        fid = fid_score.calculate_fid_given_paths(
            [real_stats_path, generated_dir],
            batch_size=50,
            device=device,
            dims=2048,
        )
        return float(fid)
    except ImportError:
        logger.warning("pytorch-fid not installed. Returning placeholder FID.")
        return -1.0
    except Exception as e:
        logger.warning(f"FID computation failed: {e}")
        return -1.0


# ---------------------------------------------------------------------------
# Single sampling run
# ---------------------------------------------------------------------------

def run_sampling(
    method: str,
    nfe: int,
    sde,
    eps_fn,
    num_samples: int,
    batch_size: int,
    img_shape: tuple,
    device: str,
    tau_smooth: float = 0.1,
    cfg_scale: float = 1.0,
    gamma: float = 0.1,
    order: int = 3,                   # only used for fixed-order DEIS
    output_dir: str = None,
) -> Dict[str, Any]:
    """
    Run a sampling method and return generated samples + statistics.

    Parameters
    ----------
    method  : "deis_r1" | "deis_r3" | "ao_deis"
    nfe     : number of function evaluations (= number of steps)
    """
    from ao_deis_sampler import AODEISSampler

    logger.info(f"Running {method.upper()}  NFE={nfe}  samples={num_samples}")

    all_samples = []
    order_logs  = []
    delta_logs  = []

    total_batches = (num_samples + batch_size - 1) // batch_size

    baseline_fallback_used = False

    for batch_idx in range(total_batches):
        cur_batch = min(batch_size, num_samples - batch_idx * batch_size)
        xT = torch.randn(cur_batch, *img_shape, device=device)

        if method == "ao_deis":
            sampler = AODEISSampler(
                sde=sde,
                eps_fn=eps_fn,
                tau_smooth=tau_smooth,
                cfg_scale=cfg_scale,
                gamma=gamma,
                order_low=1,
                order_high=3,
                verbose=False,
            )
            x0 = sampler.sample(xT, num_steps=nfe)
            order_logs.extend(sampler.order_log)
            delta_logs.extend(sampler.delta_log)

        elif method in ("deis_r1", "deis_r3"):
            # Use fixed-order tAB-DEIS from the official codebase
            fixed_order = 1 if method == "deis_r1" else 3
            try:
                from th_deis.sampler import get_sampler
                _fn = get_sampler(
                    sde=sde,
                    eps_fn=eps_fn,
                    ts_phase="t",
                    ts_order=2,
                    num_step=nfe,
                    method="t_ab",
                    ab_order=fixed_order,
                )
                x0 = _fn(xT)
            except Exception as e:
                # IMPORTANT: this is NOT a silent fallback. If the official
                # th_deis baseline fails to run, the "deis_r1"/"deis_r3"
                # numbers in this run would otherwise be quietly produced
                # by our own AODEISSampler (with order fixed) instead of
                # the actual reference implementation -- which would
                # invalidate any "AO-DEIS vs DEIS" comparison without
                # anyone noticing. We log it loudly and tag the result so
                # it can be disclosed/excluded, instead of hiding it.
                logger.error(
                    f"OFFICIAL th_deis BASELINE FAILED for {method} (NFE={nfe}): {e}\n"
                    f"Falling back to AODEISSampler with order fixed at {fixed_order}. "
                    f"This result is NOT from the reference th_deis implementation -- "
                    f"do not report it as such without disclosing this fallback."
                )
                baseline_fallback_used = True
                sampler = AODEISSampler(
                    sde=sde,
                    eps_fn=eps_fn,
                    tau_smooth=999.0,          # always pick fixed_order
                    cfg_scale=1.0,
                    order_low=fixed_order,
                    order_high=fixed_order,
                )
                x0 = sampler.sample(xT, num_steps=nfe)

        elif method == "ddim":
            # DDIM = tAB-DEIS with r=0
            sampler = AODEISSampler(
                sde=sde,
                eps_fn=eps_fn,
                tau_smooth=999.0,
                cfg_scale=1.0,
                order_low=0,
                order_high=0,
            )
            x0 = sampler.sample(xT, num_steps=nfe)
        else:
            raise ValueError(f"Unknown method: {method}")

        all_samples.append(x0.cpu())

    all_samples = torch.cat(all_samples, dim=0)[:num_samples]

    # Optionally save samples
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        sample_path = os.path.join(output_dir, f"{method}_nfe{nfe}_samples.pt")
        torch.save(all_samples, sample_path)
        logger.info(f"Saved samples → {sample_path}")

    result = {
        "method"      : method,
        "nfe"         : nfe,
        "num_samples" : num_samples,
        "sample_mean" : float(all_samples.mean()),
        "sample_std"  : float(all_samples.std()),
        "baseline_fallback_used": baseline_fallback_used,
    }

    if order_logs:
        result["mean_order"]  = float(np.mean(order_logs))
        result["frac_high"]   = float(np.mean([o == 3 for o in order_logs]))
        result["mean_delta"]  = float(np.mean(delta_logs))

    return result, all_samples


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Build SDE
    try:
        sde = build_vpsde(device)
    except ImportError as e:
        logger.error(str(e))
        sys.exit(1)

    # Build / load score network
    if args.checkpoint and os.path.isfile(args.checkpoint):
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        model = torch.load(args.checkpoint, map_location=device)
        model.eval()
    else:
        logger.warning("No checkpoint provided – using MockScoreNet (outputs are noise).")
        model = MockScoreNet(img_size=32, channels=3).to(device)
        model.eval()

    def eps_fn(x: torch.Tensor, t) -> torch.Tensor:
        """Wrapper around score model."""
        import jax.numpy as jnp
        if isinstance(t, (float, int)):
            t_scalar = torch.tensor(t, dtype=torch.float32, device=device)
        else:
            t_scalar = torch.tensor(float(t), dtype=torch.float32, device=device)
        t_batch = t_scalar.expand(x.shape[0])
        with torch.no_grad():
            return model(x, t_batch)

    # Experiment configuration
    methods = ["ddim", "deis_r1", "deis_r3", "ao_deis"]
    nfe_list = [5, 10, 15, 20]

    results = []
    os.makedirs(args.output_dir, exist_ok=True)

    for nfe in nfe_list:
        for method in methods:
            try:
                result, samples = run_sampling(
                    method=method,
                    nfe=nfe,
                    sde=sde,
                    eps_fn=eps_fn,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    img_shape=(3, 32, 32),
                    device=device,
                    tau_smooth=args.tau_smooth,
                    cfg_scale=args.cfg_scale,
                    gamma=args.gamma,
                    output_dir=args.output_dir,
                )

                # FID
                if args.real_stats and os.path.isdir(args.output_dir):
                    generated_dir = os.path.join(args.output_dir, f"{method}_nfe{nfe}")
                    os.makedirs(generated_dir, exist_ok=True)
                    # Save images as PNG for FID computation
                    _save_images_for_fid(samples, generated_dir)
                    result["fid"] = compute_fid(args.real_stats, generated_dir, device)

                results.append(result)
                logger.info(f"  {method:12s}  NFE={nfe:2d}  → {json.dumps({k: round(v,4) if isinstance(v, float) else v for k, v in result.items() if not isinstance(v, list)})}")

            except Exception as e:
                logger.error(f"  {method} NFE={nfe} FAILED: {e}")
                import traceback; traceback.print_exc()

    # Save results
    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved → {results_path}")

    # Print table
    _print_results_table(results)


def _save_images_for_fid(samples: torch.Tensor, out_dir: str):
    """Save generated images as PNG for pytorch-fid."""
    try:
        from torchvision.utils import save_image
        for i, img in enumerate(samples):
            save_image(img.clamp(-1, 1) * 0.5 + 0.5, os.path.join(out_dir, f"{i:05d}.png"))
    except ImportError:
        pass


def _print_results_table(results: List[Dict]):
    print("\n" + "="*70)
    print(f"{'Method':<14} {'NFE':>4}  {'FID':>8}  {'MeanOrder':>10}  {'FracHigh':>9}")
    print("-"*70)
    for r in results:
        fid     = f"{r.get('fid', float('nan')):.2f}"
        order   = f"{r.get('mean_order', '-'):.2f}" if 'mean_order' in r else "   -"
        frac    = f"{r.get('frac_high', '-'):.2f}"  if 'frac_high'  in r else "   -"
        print(f"{r['method']:<14} {r['nfe']:>4}  {fid:>8}  {order:>10}  {frac:>9}")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AO-DEIS Experiments")
    parser.add_argument("--checkpoint",   type=str,   default=None,   help="Path to pre-trained score model checkpoint")
    parser.add_argument("--real_stats",   type=str,   default=None,   help="Path to pre-computed FID statistics for real images")
    parser.add_argument("--output_dir",   type=str,   default="results", help="Output directory for samples and results")
    parser.add_argument("--num_samples",  type=int,   default=100,    help="Number of images to generate per config")
    parser.add_argument("--batch_size",   type=int,   default=16,     help="Sampling batch size")
    parser.add_argument("--tau_smooth",   type=float, default=0.1,    help="Base smoothness threshold tau_0")
    parser.add_argument("--cfg_scale",    type=float, default=1.0,    help="CFG guidance scale w (1.0 = unconditional)")
    parser.add_argument("--gamma",        type=float, default=0.1,    help="Guidance sensitivity coefficient gamma")
    args = parser.parse_args()
    main(args)
