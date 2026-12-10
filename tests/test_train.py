import mlflow.pytorch
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

from train import NeuralNetwork, evaluate, example_images, train_epoch

# Random images shaped like Fashion-MNIST, so the tests need no download and no MLflow server.
DATA = datasets.FakeData(size=64, image_size=(1, 28, 28), num_classes=10, transform=ToTensor())


def test_training_lowers_the_loss():
    torch.manual_seed(0)
    loader = DataLoader(DATA, batch_size=16)
    model = NeuralNetwork()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    before, _ = evaluate(loader, model, loss_fn)
    for _ in range(5):
        train_epoch(loader, model, loss_fn, optimizer)
    after, accuracy = evaluate(loader, model, loss_fn)

    assert after < before
    assert 0 <= accuracy <= 1


def test_saved_model_takes_any_number_of_images(tmp_path):
    mlflow.pytorch.save_model(NeuralNetwork(), tmp_path / "model", input_example=example_images(DATA))
    model = mlflow.pytorch.load_model(str(tmp_path / "model"))

    for count in (1, 5):
        images = torch.stack([DATA[i][0] for i in range(count)])
        assert model(images).shape == (count, 10)
