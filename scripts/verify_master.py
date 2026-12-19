"""Automated acoustic quality gate for rendered WAV masters (Full & Instrumental)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt


def _k_weight(stereo: np.ndarray, sr: int) -> np.ndarray:
    w0 = 2.0 * np.pi * 1681.0 / sr
    a_amp = 10.0 ** (4.0 / 40.0)
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / 2.0 * np.sqrt((a_amp + 1.0 / a_amp) * (1.0 / 0.7 - 1.0) + 2.0)
    two_sq = 2.0 * np.sqrt(a_amp) * alpha
    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cosw + two_sq)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cosw)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cosw - two_sq)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cosw + two_sq
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cosw)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cosw - two_sq
    sos_hs = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    y = sosfilt(sos_hs, stereo, axis=0)
    sos_hp = butter(2, 38.0 / (0.5 * sr), btype="highpass", output="sos")
    return sosfilt(sos_hp, y, axis=0)


def measure_metrics(stereo: np.ndarray, sr: int) -> dict[str, float | int]:
    dur = len(stereo) / float(sr)
    peak = float(np.max(np.abs(stereo)))
    peak_db = 20.0 * np.log10(peak + 1e-12)

    # 4x oversampled True Peak
    up_l = resample_poly(stereo[:, 0], 4, 1)
    up_r = resample_poly(stereo[:, 1], 4, 1)
    tp = float(max(np.max(np.abs(up_l)), np.max(np.abs(up_r))))
    tp_db = 20.0 * np.log10(tp + 1e-12)

    kw = _k_weight(stereo, sr)
    lufs = float(-0.691 + 10.0 * np.log10(max(float(np.mean(kw[:, 0] ** 2 + kw[:, 1] ** 2)), 1e-12)))
    clips = int(np.sum(np.abs(stereo) >= 0.999))

    l_ch = stereo[:, 0] - np.mean(stereo[:, 0])
    r_ch = stereo[:, 1] - np.mean(stereo[:, 1])
    corr = float(np.sum(l_ch * r_ch) / (np.sqrt(np.sum(l_ch ** 2) * np.sum(r_ch ** 2)) + 1e-12))

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    mag2 = np.abs(np.fft.rfft(mono)) ** 2
    tot = float(np.sum(mag2) + 1e-12)
    low_r = float(np.sum(mag2[(freqs >= 20.0) & (freqs < 250.0)]) / tot)
    mid_r = float(np.sum(mag2[(freqs >= 250.0) & (freqs < 4000.0)]) / tot)
    hi_r = float(np.sum(mag2[(freqs >= 4000.0) & (freqs <= 16000.0)]) / tot)

    return {
        "duration_sec": dur,
        "peak_dbfs": peak_db,
        "true_peak_dbtp": tp_db,
        "lufs": lufs,
        "clips": clips,
        "stereo_corr": corr,
        "low_ratio": low_r,
        "mid_ratio": mid_r,
        "high_ratio": hi_r,
    }


def verify_wav(path: Path, min_sec: float, max_sec: float) -> bool:
    if not path.exists():
        print(f"FAIL: missing file {path}")
        return False
    sr, data = wavfile.read(str(path))
    if data.ndim != 2 or data.shape[1] != 2:
        print(f"FAIL: {path.name} is not 2-channel stereo (shape={data.shape})")
        return False

    if data.dtype == np.int16:
        stereo = data.astype(np.float64) / 32767.0
    elif data.dtype == np.int32:
        stereo = data.astype(np.float64) / 2147483647.0
    else:
        stereo = data.astype(np.float64)

    m = measure_metrics(stereo, int(sr))
    checks = [
        (f"duration {min_sec:.0f}..{max_sec:.0f}s", min_sec <= m["duration_sec"] <= max_sec, f"{m['duration_sec']:.2f}s"),
        ("zero clipped samples (|x|>=0.999)", m["clips"] == 0, f"{m['clips']}"),
        ("sample peak -2.0..-0.5 dBFS", -2.0 <= m["peak_dbfs"] <= -0.5, f"{m['peak_dbfs']:.2f} dBFS"),
        ("true peak <= -0.8 dBTP", m["true_peak_dbtp"] <= -0.8, f"{m['true_peak_dbtp']:.2f} dBTP"),
        ("loudness -14.0..-8.5 LUFS", -14.0 <= m["lufs"] <= -8.5, f"{m['lufs']:.2f} LUFS"),
        ("low band (20-250Hz) 10%..75%", 0.10 <= m["low_ratio"] <= 0.75, f"{m['low_ratio']*100:.1f}%"),
        ("mid band (250-4kHz) >= 15%", m["mid_ratio"] >= 0.15, f"{m['mid_ratio']*100:.1f}%"),
        ("high band (4k-16kHz) 0.5%..22%", 0.005 <= m["high_ratio"] <= 0.22, f"{m['high_ratio']*100:.1f}%"),
        ("stereo correlation -0.2..0.98", -0.2 <= m["stereo_corr"] <= 0.98, f"{m['stereo_corr']:.3f}"),
    ]

    print(f"=== Verifying {path.name} (sr={sr}) ===")
    ok_all = True
    for label, ok, val in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {val}")
        if not ok:
            ok_all = False
    return ok_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify rendered WAV master quality metrics.")
    parser.add_argument("wavs", nargs="+", type=Path, help="WAV file(s) to verify.")
    parser.add_argument("--min-sec", type=float, default=10.0, help="Minimum expected duration in seconds.")
    parser.add_argument("--max-sec", type=float, default=600.0, help="Maximum expected duration in seconds.")
    args = parser.parse_args()

    results = [verify_wav(p, args.min_sec, args.max_sec) for p in args.wavs]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
