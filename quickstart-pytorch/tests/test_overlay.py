import unittest

import torch
from torch.utils.data import Dataset, Subset

from pytorchexample.experiments.poisoning.overlay import (
    OverlayPoisonedDataset,
    make_overlay_transform,
    validate_overlay_config,
)
from pytorchexample.experiments.poisoning.label_flipping import (
    select_poisoned_clients,
)


class LabeledImageDataset(Dataset):
    def __init__(self, num_examples: int):
        self.images = torch.zeros((num_examples, 1, 28, 28))
        self.labels = torch.arange(num_examples)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class OverlayPoisonedDatasetTests(unittest.TestCase):
    def test_patch_fills_bottom_right_corner_only(self):
        dataset = LabeledImageDataset(2)

        poisoned = OverlayPoisonedDataset(dataset, patch_size=6, intensity=1.0)

        image, label = poisoned[0]
        self.assertTrue(torch.all(image[:, -6:, -6:] == 1.0))
        self.assertTrue(torch.all(image[:, :22, :] == 0.0))
        self.assertTrue(torch.all(image[:, :, :22] == 0.0))
        self.assertEqual(label.item(), 0)

    def test_patch_does_not_mutate_the_underlying_image(self):
        dataset = LabeledImageDataset(1)
        original = dataset.images[0].clone()

        poisoned = OverlayPoisonedDataset(dataset, patch_size=6, intensity=1.0)
        poisoned[0]

        self.assertTrue(torch.equal(dataset.images[0], original))

    def test_label_is_unchanged(self):
        dataset = LabeledImageDataset(3)

        poisoned = OverlayPoisonedDataset(dataset, patch_size=4, intensity=-1.0)

        labels = [poisoned[index][1].item() for index in range(3)]
        self.assertEqual(labels, [0, 1, 2])

    def test_len_matches_wrapped_dataset(self):
        dataset = LabeledImageDataset(5)
        poisoned = OverlayPoisonedDataset(dataset, patch_size=6, intensity=1.0)
        self.assertEqual(len(poisoned), 5)


class MakeOverlayTransformTests(unittest.TestCase):
    def test_transform_only_poisons_selected_clients(self):
        dataset = LabeledImageDataset(4)
        client_subset = Subset(dataset, [0, 1, 2, 3])
        transform = make_overlay_transform([1], patch_size=6, intensity=1.0)

        clean_client = transform(client_subset, 0)
        poisoned_client = transform(client_subset, 1)

        self.assertIs(clean_client, client_subset)
        self.assertIsInstance(poisoned_client, OverlayPoisonedDataset)
        image, _ = poisoned_client[0]
        self.assertTrue(torch.all(image[:, -6:, -6:] == 1.0))

    def test_every_image_of_a_poisoned_client_is_patched(self):
        dataset = LabeledImageDataset(10)
        client_subset = Subset(dataset, list(range(10)))
        transform = make_overlay_transform([2], patch_size=6, intensity=1.0)

        poisoned = transform(client_subset, 2)

        for index in range(10):
            image, _ = poisoned[index]
            self.assertTrue(torch.all(image[:, -6:, -6:] == 1.0))

    def test_reproducible_client_selection_matches_label_flipping_helper(self):
        selected = select_poisoned_clients(20, 4, seed=42)
        self.assertEqual(len(selected), 4)
        self.assertEqual(selected, select_poisoned_clients(20, 4, seed=42))

        transform = make_overlay_transform(selected, patch_size=6, intensity=1.0)
        dataset = LabeledImageDataset(1)
        subset = Subset(dataset, [0])
        self.assertIsInstance(transform(subset, selected[0]), OverlayPoisonedDataset)
        untouched_client = next(c for c in range(20) if c not in selected)
        self.assertIs(transform(subset, untouched_client), subset)


class ValidateOverlayConfigTests(unittest.TestCase):
    def test_accepts_the_published_configuration(self):
        validate_overlay_config(
            num_clients=20, num_poisoned_clients=4, patch_size=6, intensity=1.0
        )

    def test_rejects_non_integer_counts(self):
        with self.assertRaises(TypeError):
            validate_overlay_config(
                num_clients=20.0, num_poisoned_clients=4, patch_size=6, intensity=1.0
            )
        with self.assertRaises(TypeError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=4, patch_size=6.0, intensity=1.0
            )

    def test_rejects_poisoned_client_count_out_of_range(self):
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=21, patch_size=6, intensity=1.0
            )
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=-1, patch_size=6, intensity=1.0
            )

    def test_rejects_non_positive_patch_size_when_clients_are_poisoned(self):
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=4, patch_size=0, intensity=1.0
            )

    def test_allows_zero_patch_size_when_no_clients_are_poisoned(self):
        validate_overlay_config(
            num_clients=20, num_poisoned_clients=0, patch_size=0, intensity=0.0
        )

    def test_rejects_intensity_outside_normalized_pixel_range(self):
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=4, patch_size=6, intensity=1.5
            )
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20, num_poisoned_clients=4, patch_size=6, intensity=-1.5
            )

    def test_rejects_non_finite_intensity(self):
        with self.assertRaises(ValueError):
            validate_overlay_config(
                num_clients=20,
                num_poisoned_clients=4,
                patch_size=6,
                intensity=float("nan"),
            )


if __name__ == "__main__":
    unittest.main()
