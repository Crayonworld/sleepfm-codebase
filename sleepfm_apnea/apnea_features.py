"""Feature transforms for the apnea SleepFM experiment."""

from __future__ import annotations

import numpy as np
from scipy import signal

STFT_CONFIG = {
    "n_fft": 256,
    "win_length": 256,
    "hop_length": 128,
    "center": False,
}


def eeg_stft_transform(
    waveform: np.ndarray,
    n_fft: int = STFT_CONFIG["n_fft"],
    win_length: int = STFT_CONFIG["win_length"],
    hop_length: int = STFT_CONFIG["hop_length"],
    center: bool = STFT_CONFIG["center"],
) -> np.ndarray:
    """Return log-magnitude STFT as an EffNet-ready [channels * freq, time] array."""
    eeg = np.asarray(waveform, dtype=np.float32)
    if eeg.ndim != 2:
        raise ValueError(f"Expected [channels, time], got shape {eeg.shape}")
    if center:
        pad = n_fft // 2
        eeg = np.pad(eeg, ((0, 0), (pad, pad)), mode="reflect")

    _, _, zxx = signal.stft(
        eeg,
        fs=1.0,
        window="hann",
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=n_fft,
        boundary=None,
        padded=False,
        axis=-1,
    )
    magnitude = np.log1p(np.abs(zxx)).astype(np.float32, copy=False)
    return magnitude.reshape(eeg.shape[0] * (n_fft // 2 + 1), magnitude.shape[-1])
