from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.analysis import (
    collect_perturbations,
    perturbation_pca,
    radial_power_spectrum,
    subspace_similarity,
    write_analysis_summary,
    write_pca_csv,
    write_spectrum_csv,
    write_subspace_matrix_csv,
)
from aegexp.checkpoint import load_generator_final
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.generator import Generator
from aegexp.runtime import device_from_arg, init_wandb, prepare_output_dir, set_seed, wandb_table_from_rows

DEFAULT_GENERATORS = ["H_resnet", "H_vit", "H_mixer", "H_mixed_small", "H_RV", "H_RM", "H_VM"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run perturbation spectrum/PCA analysis.")
    add_common_args(parser)
    parser.add_argument("--generators", nargs="*", default=DEFAULT_GENERATORS)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--pca-components", type=int, default=32)
    parser.add_argument("--subspace-k", type=int, default=8)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = config_from_args(args)
    prepare_output_dir(cfg)
    set_seed(cfg.seed)
    device = device_from_arg(args.device)
    run = init_wandb(cfg, job_type="analysis", name=f"{cfg.dataset}-analysis")
    _, test_loader = make_loaders(cfg)

    result_dir = Path(cfg.output_dir) / "results"
    summary_rows = []
    components_by_gen: dict[str, np.ndarray] = {}

    for h in args.generators:
        gen = Generator(cfg.img_size, cfg.in_channels, cfg.num_classes, cfg.z_dim, cfg.epsilon)
        if not load_generator_final(cfg, gen, h, device):
            print(f"warning: missing generator {h}; skipping")
            continue
        deltas = collect_perturbations(gen, test_loader, device, args.max_batches)
        freqs, power = radial_power_spectrum(deltas)
        ev, components = perturbation_pca(deltas, n_components=args.pca_components)
        components_by_gen[h] = components

        summary_rows.append({
            "generator": h,
            "abs_max": float(deltas.abs().max().item()),
            "abs_mean": float(deltas.abs().mean().item()),
            "peak_freq": int(freqs[power.argmax()]),
            "pc1_var": float(ev[0]) if len(ev) else 0.0,
            "pc5_cum_var": float(ev[:5].sum()) if len(ev) >= 5 else float(ev.sum()),
        })

        # Per-generator full spectra and PCA curves.
        write_spectrum_csv(result_dir / f"perturbation_spectrum_{h}.csv", h, freqs, power)
        write_pca_csv(result_dir / f"perturbation_pca_{h}.csv", h, ev)

        print(f"{h}: abs_mean={deltas.abs().mean().item():.4f} peak_freq={freqs[power.argmax()]} pc1={ev[0]:.4f}")

    write_analysis_summary(result_dir / "perturbation_analysis.csv", summary_rows)

    # Pairwise subspace similarity matrix across generators that loaded.
    if len(components_by_gen) >= 2:
        names = list(components_by_gen.keys())
        sims = np.zeros((len(names), len(names)), dtype=float)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                sims[i, j] = subspace_similarity(
                    components_by_gen[a], components_by_gen[b], k=args.subspace_k
                )
        write_subspace_matrix_csv(result_dir / "perturbation_subspace_similarity.csv", names, sims)
        print(f"wrote subspace similarity matrix ({len(names)}x{len(names)})")

    if run is not None:
        import wandb
        table = wandb_table_from_rows(
            run,
            ["generator", "abs_max", "abs_mean", "peak_freq", "pc1_var", "pc5_cum_var"],
            [[row.get(c) for c in ["generator", "abs_max", "abs_mean", "peak_freq", "pc1_var", "pc5_cum_var"]] for row in summary_rows],
        )
        run.log({"analysis/perturbation_summary": table})
        for row in summary_rows:
            h = row["generator"]
            for key, value in row.items():
                if key != "generator":
                    run.summary[f"analysis/{h}/{key}"] = value
        artifact = wandb.Artifact(f"{cfg.dataset}-perturbation-analysis", type="results")
        for p in result_dir.glob("perturbation*.csv"):
            artifact.add_file(str(p))
        run.log_artifact(artifact)
        run.finish()

    print(f"wrote results to {result_dir}")


if __name__ == "__main__":
    main()
