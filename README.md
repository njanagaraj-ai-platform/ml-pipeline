# training

Trains a small image classifier on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) with PyTorch, on
CPU, and logs each run to MLflow. Each run registers a new version of the `fashion-mnist` model, and the model API
serves the latest one.

The model and training loop follow PyTorch's
[quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html). With the default settings it
trains in under a minute on the VM and reaches about 87% accuracy on the test images.

## Run it

You need the VM from the [infra](https://github.com/njanagaraj-ai-platform/infra) repo, with MLflow running. The VM
shares no folders with your Mac, so clone this repo inside it:

```sh
limactl shell platform
git clone https://github.com/njanagaraj-ai-platform/training.git
cd training
sudo docker compose run --rm train
```

The first run downloads Fashion-MNIST, about 30 MB, into the `training_data` volume. Later runs use that copy.

To change the settings, add them to the command, for example `sudo docker compose run --rm train --epochs 10`.

| Setting | Default | What it does |
|---|---|---|
| `--epochs` | 5 | How many times training goes through all 60,000 images |
| `--batch-size` | 64 | How many images go into each training step |
| `--lr` | 0.1 | Learning rate: how big each step is |
| `--seed` | 0 | Seeds the random numbers, so the same settings give the same model |

## How it connects

The container joins the `platform` Docker network and sends everything to MLflow at `http://mlflow:5000`. MLflow keeps
the run in Postgres and the model files in its own volume. Open https://mlflow.localhost:8443 on your Mac to see them:

- **Experiments, `fashion-mnist`**: each run's settings, its loss and accuracy per epoch, and its model.
- **Models, `fashion-mnist`**: one version per run. The model API loads the latest.

## Working on it

Install [uv](https://docs.astral.sh/uv/) and [pre-commit](https://pre-commit.com/), then:

```sh
pre-commit install
uv run pytest
```

The tests train on random images, so they need no download and no MLflow server. CI runs them, pre-commit, a gitleaks
scan of the whole history, and a check that the image builds and starts.

To change a dependency, edit `pyproject.toml` and run `uv lock`. uv skips releases less than a week old, as
Dependabot does, and takes PyTorch from its CPU-only index.
