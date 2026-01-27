from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_mnist_dataloader(batch_size: int = 128) -> DataLoader:
    """Returns a DataLoader for the MNIST dataset."""

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    train_dataset = datasets.MNIST(
        "./data", train=True, download=True, transform=transform
    )
    return DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)
