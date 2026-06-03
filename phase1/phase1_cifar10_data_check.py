from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform,
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
)

images, labels = next(iter(train_loader))

print("classes:", train_dataset.classes)
print("images shape:", images.shape)
print("labels shape:", labels.shape)
print("image min:", images.min().item())
print("image max:", images.max().item())
print("labels first 10:", labels[:10].tolist())

images = images.to(device)
labels = labels.to(device)

print("images device:", images.device)
print("labels device:", labels.device)
print("train size:", len(train_dataset))
print("test size:", len(test_dataset))
