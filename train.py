"""Train a small Fashion-MNIST classifier and log the run to MLflow."""

import argparse

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

# The experiment and the registered model share this name. The model API loads the model's latest version.
NAME = "fashion-mnist"


# The model and the training loop follow PyTorch's quickstart, which also uses Fashion-MNIST:
# https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.linear_relu_stack(self.flatten(x))


def train_epoch(dataloader, model, loss_fn, optimizer):
    """Train the model on every batch once, and return the mean loss."""
    model.train()
    total = 0.0
    for X, y in dataloader:
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total += loss.item() * len(X)
    return total / len(dataloader.dataset)


def evaluate(dataloader, model, loss_fn):
    """Return the model's mean loss and accuracy on a dataset."""
    model.eval()
    loss, correct = 0.0, 0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            loss += loss_fn(pred, y).item() * len(X)
            correct += (pred.argmax(1) == y).sum().item()
    size = len(dataloader.dataset)
    return loss / size, correct / size


def example_images(dataset):
    """Return two images from a dataset, for MLflow to record the model's input and output shapes.

    MLflow saves the model with torch.export, which fixes any dimension of size 1. A batch of one image would make the
    saved model accept only one image at a time.
    """
    return torch.stack([dataset[i][0] for i in range(2)]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    # The quickstart's 1e-3 reaches 65% accuracy in 5 epochs. 0.1 reaches about 87%.
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate")
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the random numbers, so the same settings give the same model"
    )
    parser.add_argument("--data", default="/data", help="folder for the Fashion-MNIST download")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    train_data = datasets.FashionMNIST(root=args.data, train=True, download=True, transform=ToTensor())
    test_data = datasets.FashionMNIST(root=args.data, train=False, download=True, transform=ToTensor())
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)

    model = NeuralNetwork()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    # Logging follows MLflow's PyTorch guide: https://mlflow.org/docs/latest/ml/deep-learning/pytorch/
    mlflow.set_experiment(NAME)
    with mlflow.start_run():
        mlflow.log_params({"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed})
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(train_loader, model, loss_fn, optimizer)
            test_loss, accuracy = evaluate(test_loader, model, loss_fn)
            mlflow.log_metrics({"train_loss": train_loss, "test_loss": test_loss, "accuracy": accuracy}, step=epoch)
            print(f"epoch {epoch}: train loss {train_loss:.3f}, test loss {test_loss:.3f}, accuracy {accuracy:.3f}")

        example = example_images(test_data)
        mlflow.pytorch.log_model(model, name="model", input_example=example, registered_model_name=NAME)


if __name__ == "__main__":
    main()
