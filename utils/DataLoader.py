from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datasets"
AUGMENTED_DIR = DATASET_DIR / "dataset_augmented" / "bmp"

AUGMENTATION = v2.Compose([
    v2.Grayscale(num_output_channels=1),
    v2.ToImage(),
    v2.RandomAffine(degrees=(-12,12), translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
    v2.RandomPerspective(distortion_scale=0.2, p=0.3),
    v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.3),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    v2.ToDtype(torch.float32, scale=True),
])

TRANSFORM = v2.Compose([
    v2.Grayscale(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


def compute_class_weights(dataset) -> torch.Tensor:
    targets = torch.as_tensor(dataset.targets, dtype=torch.long)
    k = len(dataset.classes)
    counts = torch.bincount(targets, minlength=k).double()
    weights = torch.where(counts > 0, len(targets) / (k * counts.clamp(min=1)), 0.0)
    return weights.float()


def compute_mean_std(dataset, batch_size: int = 256, num_workers: int = 0) -> tuple[list[float], list[float]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    total, s, s2 = 0, None, None
    for x, _ in loader:
        x = x.double().flatten(2)
        if s is None:
            s = torch.zeros(x.shape[1], dtype=torch.float64)
            s2 = torch.zeros_like(s)
        s += x.sum(dim=(0, 2))
        s2 += (x ** 2).sum(dim=(0, 2))
        total += x.shape[0] * x.shape[2]
    if total == 0:
        raise ValueError("dataset vide")
    mean = s / total
    std = (s2 / total - mean ** 2).clamp(min=0).sqrt()
    return mean.tolist(), std.tolist()


def build_transform(mean, std):
    return v2.Compose([*TRANSFORM.transforms, v2.Normalize(mean, std)])


def build_augmentation(mean, std):
    return v2.Compose([*AUGMENTATION.transforms, v2.Normalize(mean, std)])


def _is_original(path: str) -> bool:
    name = Path(path).name
    return name.lower().endswith(".bmp") and "_aug" not in name


def get_datasets(train_root: str | Path = AUGMENTED_DIR / "train",
                 test_root: str | Path = AUGMENTED_DIR / "test",
                 normalize: bool = True, test_with_aug: bool = False, augment: bool = False):
    train_ds = datasets.ImageFolder(root=str(train_root), transform=TRANSFORM)
    test_ds = datasets.ImageFolder(
        root=str(test_root),
        transform=TRANSFORM,
        is_valid_file=None if test_with_aug else _is_original,
    )

    class_weights = compute_class_weights(train_ds)
    mean, std = compute_mean_std(train_ds)

    if normalize:
        tf = build_transform(mean, std)
        train_ds.transform = tf
        test_ds.transform = tf

    if augment:
        train_ds.transform = build_augmentation(mean, std) if normalize else AUGMENTATION

    return train_ds, test_ds, class_weights, (mean, std)


def get_mnist_datasets(root: str | Path = DATASET_DIR, normalize: bool = True, download: bool = True,
                       augment: bool = False):
    train_ds = datasets.MNIST(str(root), train=True, download=download, transform=TRANSFORM)
    test_ds = datasets.MNIST(str(root), train=False, download=download, transform=TRANSFORM)

    class_weights = compute_class_weights(train_ds)
    mean, std = compute_mean_std(train_ds)

    if normalize:
        tf = build_transform(mean, std)
        train_ds.transform = tf
        test_ds.transform = tf

    if augment:
        train_ds.transform = build_augmentation(mean, std) if normalize else AUGMENTATION

    return train_ds, test_ds, class_weights, (mean, std)


def get_dataloaders(dataset: str = "mnist", batch_size: int = 64, num_workers: int = 0,
                    normalize: bool = True, test_with_aug: bool = False, augment: bool = False):

    name = (dataset or "mnist").lower()
    if name == "mnist":
        train_ds, test_ds, weights, norm = get_mnist_datasets(normalize=normalize, augment=augment)
    else:
        base = AUGMENTED_DIR if name == "augmented" else Path(dataset).expanduser()
        if not (base / "train").is_dir() or not (base / "test").is_dir():
            raise FileNotFoundError(f"{base}/train et {base}/test introuvables "
                                    "(lancer ./scripts/setup_project.sh ?)")
        train_ds, test_ds, weights, norm = get_datasets(base / "train", base / "test",
                                                        normalize=normalize, test_with_aug=test_with_aug,
                                                        augment=augment)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader, weights, norm, list(train_ds.classes)
