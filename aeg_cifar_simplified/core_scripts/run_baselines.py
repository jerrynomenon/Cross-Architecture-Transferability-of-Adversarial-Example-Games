from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.attacks import attack_fooling_rate, ensemble_pgd_attack, mi_fgsm_attack, pgd_attack
from aegexp.checkpoint import load_classifier
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.models import ARCH_REGISTRY, members_of
from aegexp.runtime import device_from_arg, init_wandb, prepare_output_dir, set_seed, wandb_table_from_rows
from aegexp.train_eval import evaluate_clean


def parse_args():
    parser = argparse.ArgumentParser(description="Run transfer-attack baselines.")
    add_common_args(parser)
    parser.add_argument("--surrogate", default="resnet18")
    parser.add_argument(
        "--ensemble-family",
        choices=["resnet", "vit", "mixer", "cross"],
        default="cross",
        help='"cross" mixes one S-variant from each family (the natural baseline for H_mixed_small).',
    )
    parser.add_argument("--targets-kind", choices=["target", "robust_target"], default="target")
    parser.add_argument("--allow-missing", action="store_true", help="Skip missing targets instead of failing.")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _load_ensemble(cfg, args, device):
    if args.ensemble_family == "cross":
        names = ["resnet18", "vit_s", "mixer_s"]
    else:
        names = members_of(args.ensemble_family)
    models = []
    for name in names:
        model = ARCH_REGISTRY[name].ctor(cfg)
        if not load_classifier(cfg, model, "surrogate", name, device):
            raise FileNotFoundError(f"Missing ensemble surrogate {name}")
        models.append(model)
    return names, models


def main():
    args = parse_args()
    cfg = config_from_args(args)
    prepare_output_dir(cfg)
    set_seed(cfg.seed + 30000)
    device = device_from_arg(args.device)
    run = init_wandb(cfg, job_type=f"baselines_{args.targets_kind}", name=f"{cfg.dataset}-baselines-{args.targets_kind}")
    _, test_loader = make_loaders(cfg)

    single = ARCH_REGISTRY[args.surrogate].ctor(cfg)
    if not load_classifier(cfg, single, "surrogate", args.surrogate, device):
        raise FileNotFoundError(f"Missing surrogate {args.surrogate}")

    ens_names, ensemble = _load_ensemble(cfg, args, device)

    targets = {}
    missing_targets = []
    for name, entry in ARCH_REGISTRY.items():
        model = entry.ctor(cfg)
        if load_classifier(cfg, model, args.targets_kind, name, device):
            targets[name] = model
        else:
            missing_targets.append(name)
    if missing_targets and not args.allow_missing:
        raise FileNotFoundError(f"Missing requested {args.targets_kind} targets: {missing_targets}")
    for name in missing_targets:
        print(f"warning: missing target {args.targets_kind}/{name}")
    if not targets:
        raise RuntimeError(f"No {args.targets_kind} targets loaded")

    ens_label = args.ensemble_family if args.ensemble_family != "cross" else "cross_RVM"
    attacks = {
        f"FGSM_{args.surrogate}": lambda x, y: pgd_attack(single, x, y, cfg.epsilon, cfg.epsilon, 1, random_start=False),
        f"PGD_{args.surrogate}": lambda x, y: pgd_attack(single, x, y, cfg.epsilon, cfg.pgd_alpha, cfg.pgd_steps),
        f"MI-FGSM_{args.surrogate}": lambda x, y: mi_fgsm_attack(single, x, y, cfg.epsilon, cfg.pgd_alpha, cfg.pgd_steps, cfg.mi_decay),
        f"EnsemblePGD_{ens_label}": lambda x, y: ensemble_pgd_attack(ensemble, x, y, cfg.epsilon, cfg.pgd_alpha, cfg.pgd_steps),
    }
    print(f"ensemble_members={ens_names}")

    rows = []
    target_acc = {name: evaluate_clean(model, test_loader, cfg, device) for name, model in targets.items()}
    for attack_name, attack_fn in attacks.items():
        for target_name, target in targets.items():
            fr = attack_fooling_rate(attack_fn, target, test_loader, device)
            family = ARCH_REGISTRY[target_name].family
            rows.append({
                "attack": attack_name,
                "target": target_name,
                "family": family,
                "target_clean_accuracy": target_acc[target_name],
                "fooling_rate": fr,
            })
            print(f"{attack_name} -> {target_name}: {fr:.4f}")

    out = Path(cfg.output_dir) / "results" / f"baselines_{args.targets_kind}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["attack", "target", "family", "target_clean_accuracy", "fooling_rate"])
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "surrogate": args.surrogate,
        "ensemble_family": args.ensemble_family,
        "ensemble_members": ens_names,
        "targets_kind": args.targets_kind,
        "target_clean_accuracy": target_acc,
        "missing_targets": missing_targets,
        "config": asdict(cfg),
    }
    (out.parent / f"baselines_{args.targets_kind}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if run is not None:
        import wandb
        table = wandb_table_from_rows(
            run,
            ["attack", "target", "family", "target_clean_accuracy", "fooling_rate"],
            [[r["attack"], r["target"], r["family"], r["target_clean_accuracy"], r["fooling_rate"]] for r in rows],
        )
        run.log({f"baselines/{args.targets_kind}": table})
        for r in rows:
            run.summary[f"baselines/{args.targets_kind}/{r['attack']}/{r['target']}"] = r["fooling_rate"]
        artifact = wandb.Artifact(f"{cfg.dataset}-baselines-{args.targets_kind}", type="results")
        artifact.add_file(str(out))
        artifact.add_file(str(out.parent / f"baselines_{args.targets_kind}_meta.json"))
        run.log_artifact(artifact)
        run.finish()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
