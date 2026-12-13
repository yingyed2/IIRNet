import sys
import torch
import numpy as np
import scipy.signal
import multiprocessing
from itertools import repeat

from iirnet.filter import *


class IIRFilterDataset(torch.utils.data.Dataset):
    """Dataset class to generate random IIR filters.

    method (str): Random filter sampling method. Default: 'char_poly'
        ['pass', 'parametric', 'char_poly', 'uniform_parametric']
    num_points (int): Number of points in the FFT for computing magnitude response. Default: 512
    num_examples (int): Number of filters per epoch. Default: 10,000.
    precompute (bool): Precompute `num_examples` filters before training. Default: False
    """

    def __init__(
        self,
        method="char_poly",
        num_points=512,
        max_order=10,
        min_order=None,
        num_examples=10000,
        precompute=False,
    ):
        super(IIRFilterDataset, self).__init__()
        self.num_points = num_points
        self.max_order = max_order
        self.min_order = min_order
        self.num_examples = num_examples
        self.precompute = precompute

        # assign the filter generation func
        if method == "pass":
            self.generate_filter = generate_pass_filter
        elif method == "parametric":
            self.generate_filter = generate_parametric_eq
        elif method == "char_poly":
            self.generate_filter = generate_characteristic_poly_filter
        elif method == "uniform_parametric":
            self.generate_filter = generate_uniform_parametric_eq
        elif method == "normal_biquad":
            self.generate_filter = generate_normal_biquad
        elif method == "uniform_mag_disk":
            self.generate_filter = generate_uniform_mag_disk_filter
        elif method == "gaussian_peaks":
            self.generate_filter = generate_gaussian_peaks
        elif method == "normal_poly":
            self.generate_filter = generate_normal_poly_filter
        elif method == "uniform_disk":
            self.generate_filter = generate_uniform_disk_filter
        else:
            raise ValueError(f"Invalid method: {method}")

        if self.precompute:
            self.examples = []
            params = list(repeat((num_points, max_order), times=self.num_examples))
            with multiprocessing.Pool(processes=1) as pool:
                self.examples = pool.starmap(self.generate_filter, params)
            print(f"Generated {len(self.examples)} examples.")

    def __len__(self):
        return self.num_examples

    def __getitem__(self, idx):
        if self.precompute:
            mag, phs, real, imag, sos = self.examples[idx]
        else:
            # generate random filter coeffiecents
            mag, phs, real, imag, sos = self.generate_filter(
                self.num_points,
                self.max_order,
            )

        return self.to_tensors(mag, phs, real, imag, sos)

    @staticmethod
    def to_tensors(mag, phs, real, imag, sos):
        mag_dB = 20 * np.log10(mag + 1e-8)
        mag_dB_norm = np.clip(mag_dB, a_min=-128, a_max=128) / 128

        # convert to float32 tensor
        mag_dB = torch.tensor(mag_dB.astype("float32"))
        mag_dB_norm = torch.tensor(mag_dB_norm.astype("float32"))
        phs = torch.tensor(phs.astype("float32"))
        real = torch.tensor(real.astype("float32"))
        imag = torch.tensor(imag.astype("float32"))
        sos = torch.tensor(sos.astype("float32"))

        return mag_dB, mag_dB_norm, phs, real, imag, sos


def load_abcd_validation(path, num_points, order):
    """Build the same six training tensors from the saved validation filters."""
    with np.load(path) as saved:
        groups = np.stack([saved[k] for k in "ABCD"])
    if groups.ndim != 4 or groups.shape[1] == 0 or groups.shape[2:] != ((order + 1) // 2, 6):
        raise ValueError(f"Unexpected A-D validation shape: {groups.shape}")
    sos = np.concatenate(groups).astype(np.float64)
    h = np.stack([scipy.signal.sosfreqz(s, worN=num_points)[1] for s in sos])
    if not np.isfinite(h).all():
        raise ValueError("Nonfinite validation response")
    tensors = IIRFilterDataset.to_tensors(
        np.abs(h), np.unwrap(np.angle(h)), h.real, h.imag, sos
    )
    return torch.utils.data.TensorDataset(*tensors)
