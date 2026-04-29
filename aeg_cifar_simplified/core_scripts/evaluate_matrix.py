from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.checkpoint import load_classifier, load_generator_final
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.generator import Generator
from aegexp.models import ARCH_REGISTRY, HYPOTHESES
from aegexp.runtime import device_from_arg, init_wandb, prepare_output_dir, set_seed, wandb_summary, wandb_table_from_rows
from aegexp.train_eval import evaluate_clean, generator_fooling_rate, write_matrix_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate AEG transferability matrices.")
    add_common_args(parser)
    parser.add_argument(
        "--generators",
        nargs="*",
        default=["H_resnet", "H_vit", "H_mixer", "H_mixed_small", "H_RV", "H_RM", "H_VM"],
    )
    parser.add_argument("--targets-kind", choices=["target", "robust_target"], default="target")
    parser.add_argument("--allow-missing", action="store_true", help="Skip missing generators/targets instead of failing.")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def family_cols(target_names, family_by_target, fam):
    if fam == "mixed":
        return [i for i, n in enumerate(target_names) if family_by_target[n] in {"resnet", "vit", "mixer"}]
    return [i for i, n in enumerate(target_names) if family_by_target[n] == fam]


def main():
    args = parse_args()
    cfg = config_from_args(args)
    out = prepare_output_dir(cfg)
    set_seed(cfg.seed)
    device = device_from_arg(args.device)
    run = init_wandb(cfg, job_type=f"evaluate_{args.targets_kind}", name=f"{cfg.dataset}-evaluate-{args.targets_kind}")
    _, test_loader = make_loaders(cfg)

    gens = {}
    missing_generators = []
    for h in args.generators:
        gen = Generator(cfg.img_size, cfg.in_channels, cfg.num_classes, cfg.z_dim, cfg.epsilon)
        if load_generator_final(cfg, gen, h, device):
            gens[h] = gen
        else:
            missing_generators.append(h)
    if missing_generators and not args.allow_missing:
        raise FileNotFoundError(f"Missing requested generators: {missing_generators}")
    for h in missing_generators:
        print(f"warning: missing generator {h}")
    if not gens:
        raise RuntimeError("No generators loaded")

    targets = {}
    family_by_target = {}
    missing_targets = []
    for name, entry in ARCH_REGISTRY.items():
        model = entry.ctor(cfg)
        if load_classifier(cfg, model, args.targets_kind, name, device):
            targets[name] = model
            family_by_target[name] = entry.family
        else:
            missing_targets.append(name)
    if missing_targets and not args.allow_missing:
        raise FileNotFoundError(f"Missing requested {args.targets_kind} targets: {missing_targets}")
    for name in missing_targets:
        print(f"warning: missing {args.targets_kind} target {name}")
    if not targets:
        raise RuntimeError(f"No {args.targets_kind} targets loaded")

    h_names = list(gens)
    target_names = list(targets)
    target_acc = {}
    for name, model in targets.items():
        target_acc[name] = evaluate_clean(model, test_loader, cfg, device)
        print(f"{args.targets_kind}/{name} clean_acc={target_acc[name]:.4f}")

    full = np.zeros((len(h_names), len(target_names)), dtype=float)
    for i, h in enumerate(h_names):
        for j, t in enumerate(target_names):
            full[i, j] = generator_fooling_rate(gens[h], targets[t], test_loader, cfg, device)
            print(f"{h} -> {t}: {full[i, j]:.4f}")

    fam_order = ["resnet", "vit", "mixer", "mixed", "effnet"]
    fam = np.zeros((len(h_names), len(fam_order)), dtype=float)
    fam_std = np.zeros((len(h_names), len(fam_order)), dtype=float)
    for j, f in enumerate(fam_order):
        cols = family_cols(target_names, family_by_target, f)
        fam[:, j] = full[:, cols].mean(axis=1) if cols else np.nan
        fam_std[:, j] = full[:, cols].std(axis=1) if cols else np.nan

    result_dir = Path(cfg.output_dir) / "results"
    prefix = "robust_" if args.targets_kind == "robust_target" else ""
    write_matrix_csv(result_dir / f"{prefix}transfer_full.csv", h_names, target_names, full)
    write_matrix_csv(result_dir / f"{prefix}transfer_4x5.csv", h_names, fam_order, fam)
    write_matrix_csv(result_dir / f"{prefix}transfer_4x5_std.csv", h_names, fam_order, fam_std)
    clean_rows = [["target", "family", "clean_accuracy"]]
    clean_rows.extend([[name, family_by_target[name], target_acc[name]] for name in target_names])
    (result_dir / f"{prefix}target_clean_accuracy.csv").write_text(
        "\n".join(",".join(str(x) for x in row) for row in clean_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "generators": h_names,
        "targets": target_names,
        "families": family_by_target,
        "family_order": fam_order,
        "target_clean_accuracy": target_acc,
        "hypothesis_members": {h: HYPOTHESES.get(h, []) for h in h_names},
        "config": asdict(cfg),
        "missing_generators": missing_generators,
        "missing_targets": missing_targets,
    }
    (result_dir / f"{prefix}transfer_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if run is not None:
        import wandb
        full_table = wandb_table_from_rows(
            run, ["generator", *target_names],
            [[h, *[float(v) for v in full[i]]] for i, h in enumerate(h_names)],
        )
        fam_table = wandb_table_from_rows(
            run, ["generator", *fam_order],
            [[h, *[float(v) for v in fam[i]]] for i, h in enumerate(h_names)],
        )
        clean_table = wandb_table_from_rows(
            run, ["target", "family", "clean_accuracy"],
            [[name, family_by_target[name], float(target_acc[name])] for name in target_names],
        )
        run.log({
            f"{prefix}transfer/full": full_table,
            f"{prefix}transfer/family_4x5": fam_table,
            f"{prefix}transfer/target_clean_accuracy": clean_table,
        })
        for i, h in enumerate(h_names):
            for j, fam_name in enumerate(fam_order):
                wandb_summary(run, {f"{prefix}transfer_4x5/{h}/{fam_name}": float(fam[i, j])})
        artifact = wandb.Artifact(f"{cfg.dataset}-{prefix or 'clean'}transfer-results", type="results")
        for filename in [
            f"{prefix}transfer_full.csv",
            f"{prefix}transfer_4x5.csv",
            f"{prefix}transfer_4x5_std.csv",
            f"{prefix}target_clean_accuracy.csv",
            f"{prefix}transfer_meta.json",
        ]:
            artifact.add_file(str(result_dir / filename))
        run.log_artifact(artifact)
        run.finish()
    print(f"wrote results to {result_dir}")


if __name__ == "__main__":
    main()
