"""Overlay feature-poisoning helpers shared by client and server apps."""

import math
from collections.abc import Callable

from torch.utils.data import Dataset


class OverlayPoisonedDataset(Dataset):
    """A dataset view that stamps a fixed bright patch onto every image.

    The label is not changed. This only corrupts the image, it does not
    try to make the model predict a specific class.
    """

    def __init__(self, dataset: Dataset, patch_size: int, intensity: float) -> None:
        self.dataset = dataset
        self.patch_size = patch_size
        self.intensity = intensity

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        poisoned = image.clone()
        poisoned[:, -self.patch_size :, -self.patch_size :] = self.intensity
        return poisoned, label


def validate_overlay_config(
    num_clients: int,
    num_poisoned_clients: int,
    patch_size: int,
    intensity: float,
) -> None:
    """Validate overlay poisoning settings shared by client and server apps."""
    integer_values = {
        "num-clients": num_clients,
        "poison-num-clients": num_poisoned_clients,
        "overlay-patch-size": patch_size,
    }
    for name, value in integer_values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"Configuration value {name!r} must be an integer.")
    if num_clients <= 0:
        raise ValueError("num-clients must be greater than zero.")
    if not 0 <= num_poisoned_clients <= num_clients:
        raise ValueError(
            "poison-num-clients must be between zero and num-clients."
        )
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
        raise TypeError("Configuration value 'overlay-intensity' must be numeric.")
    if not math.isfinite(intensity):
        raise ValueError("overlay-intensity must be finite.")
    if num_poisoned_clients == 0:
        return
    if patch_size <= 0:
        raise ValueError(
            "overlay-patch-size must be greater than zero when poison-num-clients > 0."
        )
    if not -1.0 <= intensity <= 1.0:
        raise ValueError(
            "overlay-intensity must be between -1.0 and 1.0 "
            "(the pixel value range after normalization)."
        )


def make_overlay_transform(
    poisoned_client_ids: list[int],
    patch_size: int,
    intensity: float,
) -> Callable[[Dataset, int], Dataset]:
    """Create a client transform that patches a selected client's images.

    Unlike label flipping, there is no fraction setting here: every image
    of a selected client gets patched, or none do.
    """
    selected_clients = frozenset(poisoned_client_ids)

    def transform(dataset: Dataset, partition_id: int) -> Dataset:
        if partition_id not in selected_clients:
            return dataset
        return OverlayPoisonedDataset(dataset, patch_size, intensity)

    return transform
