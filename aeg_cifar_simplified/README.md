# AEG CIFAR Simplified

This folder is a cluster-safe script version of `aeg_full_experiment.ipynb`.
It intentionally stays close to the notebook implementation:

- `representation_lambda = 0.0`, matching the notebook's bare CE AEG objective.
- Main AEG rows are `H_resnet`, `H_vit`, `H_mixer`, and `H_mixed_full`.
- `H_mixed_full` is the full union:
  `resnet18 + resnet50 + vit_s + vit_b + mixer_s + mixer_b`.
- Baselines use `resnet18` and the ResNet ensemble, as in the notebook.
- CIFAR-10 keeps the notebook-style rows/metrics, but uses CIFAR-10
  fine-tuned Hugging Face ViTs for `vit_s` and `vit_b` by default. This
  replaces the notebook's from-scratch 32x32 ViTs because they were too weak
  under the cluster budget.
- CIFAR-10 also uses pretrained `timm` MLP-family models for `mixer_s` and
  `mixer_b` by default. `mixer_b` is an ImageNet-21k/1k MLP-Mixer-B model;
  `mixer_s` is a lighter pretrained gated-Mixer model, since a standard
  pretrained Mixer-S checkpoint is not as readily available.
- CIFAR-10 clean classifiers use the notebook recipe: crop/flip/RandAugment
  plus MixUp/CutMix and label smoothing.

This folder is self-contained. The reusable package lives in `aegexp/`, the
general CLI entry points live in `core_scripts/`, and the wrappers in `scripts/`
pin the notebook-equivalent experiment choices.

## Outputs

Results go under:

```text
aeg_cifar_simplified/runs/mnist/
aeg_cifar_simplified/runs/cifar10/
```

The useful files are in `results/`, including:

```text
transfer_full.csv
transfer_4x5.csv
transfer_4x5_std.csv
target_clean_accuracy.csv
baselines_target.csv
perturbation_analysis.csv
perturbation_subspace_similarity.csv
```

## CIFAR-10 Run Order

From the directory that contains `aeg_cifar_simplified/`:

```bash
cd /project/def-sponsor00/krama/cross-transferability-main
mkdir -p /home/krama/logs

cls=$(sbatch aeg_cifar_simplified/slurm/cifar_classifiers.sbatch | awk '{print $4}')
aeg=$(sbatch --dependency=afterok:$cls aeg_cifar_simplified/slurm/cifar_aeg_array.sbatch | awk '{print $4}')
sbatch --dependency=afterok:$aeg aeg_cifar_simplified/slurm/cifar_eval.sbatch
```

Optional representative PGD robust subset:

```bash
sbatch --dependency=afterok:$cls aeg_cifar_simplified/slurm/cifar_robust_subset.sbatch
```

If an AEG row hits walltime, resubmit the same array job; it resumes from
`latest.pt`.

CIFAR uses separate batch sizes for the 10 GB MIG GPU:

```text
classifier_batch_size = 64
aeg_batch_size = 32
eval_batch_size = 128
```

The classifier retry can therefore use a larger batch, while AEG keeps more
memory headroom for rows that load several classifiers.

The pretrained ViT path requires these packages to be available in the cluster
wheel cache:

```bash
transformers safetensors huggingface_hub
timm
```

If they are not available, set `use_hf_vit=false` in
`configs/cifar10.json` to return to the custom notebook-style ViTs, and set
`use_timm_mixer=false` to return to the custom notebook-style Mixers.

## MNIST Notebook-Equivalent Run

```bash
sbatch aeg_cifar_simplified/slurm/mnist_full.sbatch
```

## W&B

If `WANDB_API_KEY` is present in the environment, the Slurm files enable W&B
automatically. Otherwise they run local-only.

```bash
export WANDB_API_KEY=...
```

## Disk Notes

This version uses `H_mixed_full`, so it is more faithful to the notebook and
extended abstract but heavier than the smaller representative mixed schedule.
It still keeps only one AEG `latest.pt` per row and disables optimizer state in
that latest checkpoint by default.

If the 10 GB quota gets tight, remove completed `checkpoints/aeg_latest/`
folders first, then consider switching from `H_mixed_full` to a smaller
representative mixed row.
