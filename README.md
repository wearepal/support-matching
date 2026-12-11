# Addressing Attribute Bias with Adversarial Support-Matching

Code for the paper [Addressing Attribute Bias with Adversarial Support-Matching](https://openreview.net/forum?id=JYbnJ92TJf).

Requires Python 3.14+.

# Installation

One of the dependencies is PyTorch. If your system is not compatible with the default torch installation
(for example if you require a specific CUDA installation),
then please install this from [pytorch.org](https://pytorch.org/) as required.
If so, it's recommended that you do this first.

You can install this package, with dependencies, with `pip install .`.

Alternatively, use [uv](https://docs.astral.sh/uv/) to install the locked dependencies.
PyTorch and related packages are in two mutually exclusive dependency groups:
`cu128` installs the CUDA 12.8 build of PyTorch (Linux only) and `cpu` installs the CPU-only build.

```sh
uv sync --group cu128  # or: uv sync --group cpu
```

## Running Experiments

### ACS

This dataset will be downloaded on first use.

```
python -m src.run.supmatch +experiment=acs/fcn
```

### NICO++

This dataset has to be downloaded separately.

```
python -m src.run.supmatch +experiment=nicopp/rn50/pretrained_enc ds.root=/path/to/dataset
```

### Colored MNIST

This dataset will be downloaded automatically.

```
python -m src.run.supmatch +experiment=cmnist/2d2c labeller=gt
```

### CelebA

The code will try to download this, but the download quota is often saturated,
so it might not work immediately.

#### Without smiling males
```
python -m src.run.supmatch +experiment=celeba/sm/pt split=celeba/artifact/no_smiling_males
```

#### Without smiling females
```
python -m src.run.supmatch +experiment=celeba/sm/pt split=celeba/artifact/no_smiling_females
```

#### Without unsmiling males
```
python -m src.run.supmatch +experiment=celeba/sm/pt split=celeba/artifact/no_unsmiling_males
```

#### Without unsmiling females
```
python -m src.run.supmatch +experiment=celeba/sm/pt split=celeba/artifact/no_unsmiling_females
```

# Development

Set up the environment with all dependencies
(use `--group cu128` instead of `--group cpu` for the CUDA build of PyTorch):

```sh
uv sync -p 3.14 --group cpu
```

## Linting and type checking

These are the checks that CI runs:

```sh
uv run ruff format --diff .
uv run ruff check .
uv run ty check --exit-zero-on-warning src
uv run pytest
```

`pytest` composes every YAML file in `conf/` with Hydra and instantiates the relay it is
meant for (see `RELAY_PATTERNS` in `tests/test_configs.py`).
Files that need extra overrides (such as the CelebA experiments, which need a `split`),
that can't be composed on their own, or that are known to be broken are listed there too.

When a defaults list selects a config option that contains a `/`,
wrap the option in a list, e.g. `- override /split: [nih/sb10]`,
and use absolute paths in the defaults lists of such options, e.g. `- /split/random@_here_`.
Otherwise, Hydra 1.4 reads `split: nih/sb10` as the option `sb10` of the group `split/nih`.

## Quick end-to-end runs

To check that the training pipelines still work after a change,
run each entry point for a few steps on Colored MNIST
(which is downloaded automatically; set `ds.root=...` to choose where it is stored).
These runs only check that nothing crashes; the results will not be meaningful with so few steps.

The following overrides are common to all runs:

- `wandb.mode=disabled` turns off logging to W&B
- `alg.steps=...` (and `eval.steps=...`) shortens training
- `hydra.run.dir=...` (optional) keeps the Hydra output out of `outputs/`
- prefix the command with `CUDA_VISIBLE_DEVICES=<n>` to choose a GPU

Support matching:

```sh
uv run python -m src.run.supmatch +experiment=cmnist/2d2c labeller=gt \
    wandb.mode=disabled alg.steps=200 eval.steps=100
```

MiMin:

```sh
uv run python -m src.run.mimin ds=cmnist/2d2c split=cmnist/2d2c_sb1 ae_arch=simple labeller=gt \
    wandb.mode=disabled alg.steps=200 eval.steps=100
```

The baselines (`alg` is one of `erm`, `lff`, `sd`, `dro`, `gdro`, `jtt`):

```sh
for alg in erm lff sd dro gdro jtt; do
    uv run python -m src.run.fs ds=cmnist/2d2c split=cmnist/2d2c_sb1 labeller=gt backbone=simple \
        alg=$alg wandb.mode=disabled alg.steps=100 || echo "$alg failed"
done
```

The tabular backbone on ACS (downloads the 2018 survey data for Florida, about 140 MB, into `data/`):

```sh
uv run python -m src.run.fs ds=acs/employment_dis_fl split=acs/employment_dis dm=acs labeller=gt \
    backbone=linear alg=erm wandb.mode=disabled alg.steps=300
```

Note that the CMNIST runs need a dataset-specific split like `cmnist/2d2c_sb1`:
the default `random` split doesn't pad the images to the 32×32 that the `simple` architectures expect.
