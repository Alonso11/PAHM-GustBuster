"""Unit tests for ``pahm_model/dataloader.py``.

Covers the three behaviors flagged as critical by the L2.5 audit:
 1. Angle normalization end-points ([-120°, 120°] → [-1, 1]).
 2. Prepadding (1500 zeros prepended to PWM and angle).
 3. ``get_dataloaders`` produces non-empty splits whose total length
    equals the dataset size (regression guard on the dead ``random_split``
    cleanup from Tanda 2).
"""

import numpy as np
import pytest
import torch

# conftest already inserts pahm_model/ into sys.path.

from dataloader import PAHMDataset, get_dataloaders, collate_fn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_dataset(tmp_path):
    """Write two tiny CSVs and return a PAHMDataset over them."""
    for i, name in enumerate(["traj_a.csv", "traj_b.csv"]):
        (tmp_path / name).write_text(
            "Unnamed: 0,Latency,PWM Value,Angle\n"
            f"0,0.00,0.00,0.0\n"
            f"1,0.02,{0.10 * (i + 1)},{20.0 * (i + 1)}\n"
            f"2,0.04,0.12,{-30.0}\n",
            encoding="utf-8",
        )
    return PAHMDataset(
        root_dir=str(tmp_path),
        normalize_angles=True,
        min_angle=-120,
        max_angle=120,
    )


# ---------------------------------------------------------------------------
# 1. Angle normalization endpoints
# ---------------------------------------------------------------------------


class TestAngleNormalization:
    """``PAHMDataset.norm`` maps [-120°, 120°] → [-1, 1] linearly."""

    def test_slope_and_intercept(self, tiny_dataset):
        ds = tiny_dataset
        assert ds.angle_norm_slope == pytest.approx(2.0 / 240.0)
        assert ds.angle_norm_intercept == pytest.approx(
            1.0 - ds.angle_norm_slope * 120.0
        )

    def test_upper_bound_maps_to_one(self, tiny_dataset):
        ds = tiny_dataset
        assert ds.norm(np.array([120.0]))[0] == pytest.approx(1.0, abs=1e-6)

    def test_lower_bound_maps_to_minus_one(self, tiny_dataset):
        ds = tiny_dataset
        assert ds.norm(np.array([-120.0]))[0] == pytest.approx(-1.0, abs=1e-6)

    def test_zero_maps_to_intercept(self, tiny_dataset):
        ds = tiny_dataset
        assert ds.norm(np.array([0.0]))[0] == pytest.approx(ds.angle_norm_intercept)


# ---------------------------------------------------------------------------
# 2. Prepadding
# ---------------------------------------------------------------------------


class TestPrepadding:
    """1500 zeros are prepended to both PWM and angle sequences."""

    def test_pwm_padded_with_1500_zeros(self, tiny_dataset):
        ds = tiny_dataset
        pwm, _ = ds[0]
        assert pwm.shape[0] == 1503  # 1500 prepended + 3 data rows
        assert torch.all(pwm[:1500] == 0.0)
        # After prepadding, the first data row is PWM=0.00 (matches row 0).
        assert pwm[1500, 0] == pytest.approx(0.0)

    def test_angle_padded_with_1500_zeros(self, tiny_dataset):
        ds = tiny_dataset
        _, angle = ds[0]
        assert angle.shape[0] == 1503
        assert torch.all(angle[:1500] == 0.0)


# ---------------------------------------------------------------------------
# 3. get_dataloaders produces consistent splits
# ---------------------------------------------------------------------------


class TestGetDataloaders:
    """``get_dataloaders`` partitions the dataset without dropping rows."""

    def test_all_splits_non_empty(self, tmp_path):
        for i in range(6):
            (tmp_path / f"traj_{i}.csv").write_text(
                "Unnamed: 0,Latency,PWM Value,Angle\n"
                "0,0.00,0.00,0.0\n"
                "1,0.02,0.10,0.4\n",
                encoding="utf-8",
            )
        train_dl, val_dl, test_dl, _ = get_dataloaders(
            root_dir=str(tmp_path),
            train_split=0.5,
            val_split=0.33,
            batch_size=1,
        )
        assert len(train_dl) > 0
        assert len(val_dl) > 0
        assert len(test_dl) > 0

    def test_total_lengths_match_dataset_size(self, tmp_path):
        for i in range(6):
            (tmp_path / f"traj_{i}.csv").write_text(
                "Unnamed: 0,Latency,PWM Value,Angle\n"
                "0,0.00,0.00,0.0\n"
                "1,0.02,0.10,0.4\n",
                encoding="utf-8",
            )
        train_dl, val_dl, test_dl, dataset = get_dataloaders(
            root_dir=str(tmp_path),
            train_split=0.5,
            val_split=0.33,
            batch_size=1,
        )
        total = len(train_dl) + len(val_dl) + len(test_dl)
        assert total == len(dataset)


# ---------------------------------------------------------------------------
# 4. collate_fn padding
# ---------------------------------------------------------------------------


class TestCollateFn:
    """``collate_fn`` pads sequences to the same length and returns lengths."""

    def test_pads_to_max_length(self):
        a = (torch.zeros(3, 1), torch.zeros(3, 1))
        b = (torch.zeros(5, 1), torch.zeros(5, 1))
        seqs, lengths, targets = collate_fn([a, b])
        assert seqs.shape == (2, 5, 1)
        assert torch.equal(lengths, torch.tensor([5, 3]))  # sorted descending

    def test_returns_lengths_tensor(self):
        a = (torch.zeros(2, 1), torch.zeros(2, 1))
        seqs, lengths, targets = collate_fn([a])
        assert isinstance(lengths, torch.Tensor)
        assert lengths.tolist() == [2]
