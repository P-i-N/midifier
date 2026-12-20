"""Reference DSP front-ends mirroring the future C++20 PocketFFT implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def load_audio(
    path: str | Path,
    target_sr: int = 44100,
    mono: bool = False,
) -> tuple[np.ndarray, int]:
    """Load an audio file into float32 shape [C, N] (or [N] if mono=True) at target_sr."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [N, C]
    if sr != target_sr:
        data = soxr.resample(data, sr, target_sr, quality="HQ").astype(np.float32)
        sr = target_sr

    if mono:
        return np.mean(data, axis=1, dtype=np.float32), sr

    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data.T, dtype=np.float32), sr  # [2, N]


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D [N] or 2D [C, N] float32 audio using libsoxr HQ."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    if audio.ndim == 1:
        return soxr.resample(audio, orig_sr, target_sr, quality="HQ").astype(np.float32)
    # [C, N] -> [N, C] -> [C, N']
    out = soxr.resample(audio.T, orig_sr, target_sr, quality="HQ").astype(np.float32)
    return np.ascontiguousarray(out.T, dtype=np.float32)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert [C, N] or [N] float32 audio to 1D [N] mono."""
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    return np.mean(audio, axis=0, dtype=np.float32)


def compute_rms_db(audio: np.ndarray, floor_db: float = -120.0) -> float:
    """Compute overall RMS energy in dBFS."""
    if audio.size == 0:
        return floor_db
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms <= 1e-12:
        return floor_db
    return max(floor_db, float(20.0 * np.log10(rms)))


def periodic_hann_window(window_length: int) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(window_length, periodic=True)."""
    n = np.arange(window_length, dtype=np.float64)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / window_length)
    return win.astype(np.float32)


def stft_complex(
    audio: np.ndarray,
    n_fft: int = 4096,
    hop_length: int = 1024,
    win_length: int | None = None,
    normalized: bool = False,
    center: bool = True,
) -> np.ndarray:
    """Pure NumPy rfft STFT matching torch.stft(..., return_complex=True).

    Args:
        audio: shape [N] or [C, N] float32
    Returns:
        complex64 array of shape [F, T] (if 1D input) or [C, F, T] (if 2D input),
        where F = n_fft // 2 + 1.
    """
    squeeze = audio.ndim == 1
    x = audio[np.newaxis, :] if squeeze else audio
    x = np.asarray(x, dtype=np.float32)

    w_len = n_fft if win_length is None else win_length
    win = periodic_hann_window(w_len)
    if w_len < n_fft:
        pad_left = (n_fft - w_len) // 2
        pad_right = n_fft - w_len - pad_left
        win = np.pad(win, (pad_left, pad_right))

    if center:
        pad = n_fft // 2
        x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")

    n_samples = x.shape[1]
    if n_samples < n_fft:
        x = np.pad(x, ((0, 0), (0, n_fft - n_samples)))
        n_samples = x.shape[1]

    n_frames = 1 + (n_samples - n_fft) // hop_length
    shape = (x.shape[0], n_frames, n_fft)
    strides = (x.strides[0], x.strides[1] * hop_length, x.strides[1])
    frames = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)

    windowed = frames * win[np.newaxis, np.newaxis, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=-1).astype(np.complex64)  # [C, T, F]
    if normalized:
        spec /= np.float32(np.sqrt(n_fft))

    spec = np.transpose(spec, (0, 2, 1))  # [C, F, T]
    return spec[0] if squeeze else np.ascontiguousarray(spec)


def istft_complex(
    spec: np.ndarray,
    n_fft: int = 4096,
    hop_length: int = 1024,
    win_length: int | None = None,
    length: int | None = None,
    normalized: bool = False,
    center: bool = True,
) -> np.ndarray:
    """Pure NumPy irfft overlap-add iSTFT matching torch.istft."""
    squeeze = spec.ndim == 2
    s = spec[np.newaxis, :, :] if squeeze else spec
    s = np.asarray(s, dtype=np.complex64)  # [C, F, T]

    w_len = n_fft if win_length is None else win_length
    win = periodic_hann_window(w_len)
    if w_len < n_fft:
        pad_left = (n_fft - w_len) // 2
        pad_right = n_fft - w_len - pad_left
        win = np.pad(win, (pad_left, pad_right))

    if normalized:
        s = s * np.float32(np.sqrt(n_fft))

    c_count, _, n_frames = s.shape
    time_frames = np.fft.irfft(np.transpose(s, (0, 2, 1)), n=n_fft, axis=-1).astype(np.float32)  # [C, T, n_fft]
    time_frames *= win[np.newaxis, np.newaxis, :]

    out_len = n_fft + (n_frames - 1) * hop_length
    y = np.zeros((c_count, out_len), dtype=np.float32)
    win_sq = (win * win).astype(np.float32)
    norm_env = np.zeros(out_len, dtype=np.float32)

    for t in range(n_frames):
        start = t * hop_length
        y[:, start : start + n_fft] += time_frames[:, t, :]
        norm_env[start : start + n_fft] += win_sq

    if center:
        pad = n_fft // 2
        y = y[:, pad : (out_len - pad if length is None else pad + length)]
        norm_env = norm_env[pad : (out_len - pad if length is None else pad + length)]
    elif length is not None:
        y = y[:, :length]
        norm_env = norm_env[:length]

    mask = norm_env > 1e-11
    y[:, mask] /= norm_env[np.newaxis, mask]
    if length is not None and y.shape[1] < length:
        y = np.pad(y, ((0, 0), (0, length - y.shape[1])))

    return y[0] if squeeze else np.ascontiguousarray(y)


def slaney_mel_filterbank(
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 11000.0,
) -> np.ndarray:
    """Slaney-normalized Mel filterbank [n_mels, n_fft // 2 + 1] matching librosa / beat_this."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freq: np.ndarray | float) -> np.ndarray:
        f = np.atleast_1d(np.asarray(freq, dtype=np.float64))
        mels = f / f_sp
        log_region = f >= min_log_hz
        mels[log_region] = min_log_mel + np.log(f[log_region] / min_log_hz) / logstep
        return mels

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        m = np.atleast_1d(np.asarray(mels, dtype=np.float64))
        freqs = f_sp * m
        log_region = m >= min_log_mel
        freqs[log_region] = min_log_hz * np.exp(logstep * (m[log_region] - min_log_mel))
        return freqs

    m_min = float(hz_to_mel(fmin)[0])
    m_max = float(hz_to_mel(fmax)[0])
    mel_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = np.subtract.outer(hz_pts, fft_freqs)

    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


def beat_this_log_mel(
    audio: np.ndarray,
    sr: int = 22050,
    mel_fb: np.ndarray | None = None,
) -> np.ndarray:
    """Compute [T, 128] 50-fps Log-Mel spectrogram matching CPJKU/beat_this
    (torchaudio MelSpectrogram: n_fft=1024, hop=441, slaney, normalized='frame_length', power=1).
    """
    mono = to_mono(audio)
    if sr != 22050:
        mono = resample_audio(mono, sr, 22050)
    win = periodic_hann_window(1024)
    win_norm = float(np.sqrt(np.sum(np.square(win, dtype=np.float64))))
    spec = stft_complex(mono, n_fft=1024, hop_length=441, center=True)  # [513, T]
    mag = np.abs(spec) / np.float32(win_norm)  # power=1, normalized="frame_length"
    fb = slaney_mel_filterbank() if mel_fb is None else mel_fb
    mel = fb @ mag  # [128, T]
    log_mel = np.log1p(1000.0 * np.maximum(mel, 0.0)).astype(np.float32)
    return np.ascontiguousarray(log_mel.T)  # [T, 128]


def madmom_log_filterbank(
    sr: int = 44100,
    n_fft: int = 2048,
    bands_per_octave: int = 12,
    fmin: float = 20.0,
    fmax: float = 20000.0,
) -> np.ndarray:
    """Logarithmic triangular filterbank (84 bins -> 640 CNN features) matching ADTOF-pytorch."""
    factor = 2.0 ** (1.0 / bands_per_octave)
    freqs: list[float] = []
    f = fmin
    while f <= fmax * (1.0 + 1e-12):
        freqs.append(f)
        f *= factor
    centers = np.array(freqs, dtype=np.float64)

    n_fft_bins = n_fft // 2
    fft_freqs = np.fft.fftfreq(n_fft, 1.0 / sr)[:n_fft_bins]
    unique_bins: list[int] = []
    for freq in centers:
        b = int(np.argmin(np.abs(fft_freqs - freq)))
        if not unique_bins or b > unique_bins[-1]:
            unique_bins.append(b)

    n_filters = max(1, len(unique_bins) - 2)
    fb = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        left, center, right = unique_bins[i], unique_bins[i + 1], unique_bins[i + 2]
        if right - left < 2:
            if 0 <= left < n_fft_bins:
                fb[i, left] = 1.0
            continue
        if center > left:
            for b in range(left, center):
                fb[i, b] = (b - left) / float(center - left)
        if 0 <= center < n_fft_bins:
            fb[i, center] = 1.0
        if right > center:
            for b in range(center + 1, min(right, n_fft_bins)):
                fb[i, b] = (right - b) / float(right - center)
    row_sums = np.sum(fb, axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    fb /= row_sums
    return fb


def adtof_log_spec(
    audio: np.ndarray,
    sr: int = 44100,
    log_fb: np.ndarray | None = None,
) -> np.ndarray:
    """Compute [T, B] 100-fps logarithmic spectrogram for ADTOF drum transcription."""
    mono = to_mono(audio)
    if sr != 44100:
        mono = resample_audio(mono, sr, 44100)
    spec = stft_complex(mono, n_fft=2048, hop_length=441, center=True)
    mag = np.abs(spec)
    fb = madmom_log_filterbank() if log_fb is None else log_fb
    filtered = fb @ mag
    log_s = np.log10(filtered + 1.0).astype(np.float32)
    return np.ascontiguousarray(log_s.T)  # [T, B]


def narrowband_pitch_energy_db(
    spec_mag: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    midi_pitch: int,
    onset_sec: float,
    window_sec: float = 0.08,
) -> float:
    """Measure local fundamental + 2nd-harmonic energy (dB) in a stem around a MIDI note onset."""
    f0 = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
    bin_hz = sr / n_fft
    n_bins, n_frames = spec_mag.shape
    t0 = max(0, min(n_frames - 1, int(round(onset_sec * sr / hop_length))))
    t1 = max(t0 + 1, min(n_frames, int(round((onset_sec + window_sec) * sr / hop_length))))

    energy = 0.0
    for harmonic in (1.0, 2.0):
        fh = f0 * harmonic
        if fh >= sr * 0.5:
            continue
        center_bin = int(round(fh / bin_hz))
        lo = max(0, center_bin - 2)
        hi = min(n_bins, center_bin + 3)
        if hi > lo:
            patch = spec_mag[lo:hi, t0:t1]
            energy += float(np.mean(np.square(patch, dtype=np.float64)))

    if energy <= 1e-14:
        return -120.0
    return max(-120.0, float(10.0 * np.log10(energy)))
