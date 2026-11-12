import torch
from torchvision import datasets
from torchvision.transforms import v2

transform = v2.Compose([
    v2.Grayscale(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])

training_data = datasets.ImageFolder(
    root="../dataset_augmented/bmp/train",
    transform=transform,
)

test_data = datasets.ImageFolder(
    root="../dataset_augmented/bmp/test",
    transform=transform,
    is_valid_file=lambda p: "_aug" not in p,
)