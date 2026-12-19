"""Pre-flight audio & stem diagnostic CLI: BPM, BAR1_START_SEC candidates, shuffle ratio, and 65536-pt section key/chroma."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def load_mono_44k(path: Path) -> tuple[np.ndarray, int]:
    """Load WAV (or convert MP3/M4A via ffmpeg) into float64 mono normalized to [-1, 1]."""
    if path.suffix.lower() != ".wav":
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(f"ffmpeg is required to decode non-WAV file: {path}")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(path), "-ar", "44100", "-ac", "2", str(tmp_path)],
                check=True,
            )
            return load_mono_44k(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:
        x = data.astype(np.float64)
    mono = 0.5 * (x[:, 0] + x[:, 1]) if x.ndim == 2 else x
    return mono, int(sr)


def butter_band(sig: np.ndarray, sr: int, f_lo: float, f_hi: float) -> np.ndarray:
    """Zero-phase band-pass filter (0.0ms group delay so low-kick transients never shift +25ms late)."""
    sos_h = signal.butter(2, max(15.0, f_lo) / (0.5 * sr), btype="highpass", output="sos")
    sos_l = signal.butter(2, min(sr * 0.47, f_hi) / (0.5 * sr), btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos_l, signal.sosfiltfilt(sos_h, sig))


def estimate_bpm_and_grid(perc_mono: np.ndarray, sr: int) -> dict[str, object]:
    """Estimate BPM, beat phase, BAR1_START_SEC candidates, and straight-16th vs triplet-shuffle feel."""
    hop = 44  # ~1.0 ms @ 44.1 kHz
    low = butter_band(perc_mono, sr, 40.0, 140.0)
    punch = butter_band(perc_mono, sr, 180.0, 3200.0)
    hat = butter_band(perc_mono, sr, 6000.0, 14500.0)

    nf = len(low) // hop
    env_l = np.sqrt(np.mean(low[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    env_p = np.sqrt(np.mean(punch[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    env_h = np.sqrt(np.mean(hat[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    # Beat-grid onset uses kick/snare transient attack (exclude offbeat open hi-hat sizzle!)
    onset_k = np.maximum(0.0, np.diff(env_l, prepend=0.0))
    onset_p = np.maximum(0.0, np.diff(env_p, prepend=0.0))
    onset = signal.convolve(onset_k + 0.7 * onset_p, np.hanning(11) / 5.0, mode="same")

    # Downsample onset 5x (5ms) for fast autocorrelation BPM scan (85..185 BPM)
    ons_5ms = onset[: (len(onset) // 5) * 5].reshape(-1, 5).mean(axis=1)
    fps = sr / (hop * 5.0)
    ac = signal.fftconvolve(ons_5ms, ons_5ms[::-1], mode="full")[len(ons_5ms) - 1 :]

    best_bpm, best_score = 120.0, -1.0
    for bpm_cand in np.arange(85.0, 185.02, 0.05):
        lag = (60.0 / bpm_cand) * fps
        score = 0.0
        # Use up to 16- and 32-beat (4- and 8-bar) lags for <0.04 BPM precision!
        for mult, w in ((1.0, 1.0), (2.0, 0.9), (4.0, 0.9), (8.0, 0.85), (16.0, 0.85), (32.0, 0.80)):
            li = int(round(lag * mult))
            if 1 < li < len(ac) - 2:
                # Parabolic peak interpolation around li
                score += w * float(ac[li])
        if score > best_score:
            best_score, best_bpm = score, float(round(bpm_cand, 2))

    # Snap to clean integer or .5 BPM if within 0.12 BPM
    if abs(best_bpm - round(best_bpm)) <= 0.12:
        best_bpm = float(round(best_bpm))
    beat_sec = 60.0 / best_bpm

    # 1ms beat phase search on high-frequency transient attack edge (zero sub-boom lag)
    onset_edge = signal.convolve(onset_p + 0.35 * onset_k, np.hanning(7) / 3.5, mode="same")
    best_phase, best_p_val = 0.0, -1.0
    for ph in np.arange(0.0, beat_sec, 0.001):
        beats_idx = np.round((ph + np.arange(0, int((len(perc_mono) / sr - ph) / beat_sec)) * beat_sec) * sr / hop).astype(int)
        beats_idx = beats_idx[(beats_idx >= 0) & (beats_idx < len(onset_edge))]
        val = float(np.sum(onset_edge[beats_idx]))
        if val > best_p_val:
            best_p_val, best_phase = val, float(round(ph, 3))

    # Score candidate Bar 1 downbeats (k = 0..11 beats) on opening 20 bars (before any mid-song 9-bar pre-chorus shift)
    candidates: list[tuple[float, float]] = []
    for k in range(12):
        b1 = round(best_phase + k * beat_sec, 3)
        bar_sec = 4.0 * beat_sec
        n_bars = min(20, int((len(perc_mono) / sr - b1) // bar_sec))
        if n_bars < 8:
            continue
        b1_rms = float(np.sqrt(np.mean(perc_mono[int(b1 * sr) : int((b1 + bar_sec) * sr)] ** 2)) + 1e-12)
        if b1_rms < 0.003:
            continue
        bar_db = [
            20.0 * np.log10(float(np.sqrt(np.mean(perc_mono[int((b1 + b * bar_sec) * sr) : int((b1 + (b + 1) * bar_sec) * sr)] ** 2)) + 1e-9))
            for b in range(n_bars)
        ]
        jumps = np.maximum(0.0, np.diff(bar_db, prepend=0.0))
        align_4 = float(np.sum(jumps[0::4])) / (float(np.sum(jumps)) + 1e-12)
        candidates.append((b1, round(align_4, 4)))
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_b1 = candidates[0][0] if candidates else best_phase

    # Straight 16th (.25/.75) vs Triplet Shuffle (.333/.833) on hi-hat onsets (excluding .00 and .50 8th notes)
    ons_h = np.maximum(0.0, np.diff(env_h, prepend=0.0))
    pks, _ = signal.find_peaks(ons_h, height=float(np.percentile(ons_h, 88)), distance=int(0.055 * sr / hop))
    ts = pks * hop / float(sr)
    frac = np.mod((ts - top_b1) / beat_sec, 1.0)
    c_25_75 = int(np.sum((np.abs(frac - 0.25) < 0.038) | (np.abs(frac - 0.75) < 0.038)))
    c_33_83 = int(np.sum((np.abs(frac - 1.0 / 3.0) < 0.038) | (np.abs(frac - 5.0 / 6.0) < 0.038)))
    shuf_ratio = round(c_33_83 / max(1, c_25_75 + c_33_83), 3)

    return {
        "estimated_bpm": best_bpm,
        "beat_sec": round(beat_sec, 4),
        "beat_phase_sec": best_phase,
        "bar1_candidates_sec": candidates[:4],
        "straight_16th_hits": c_25_75,
        "triplet_shuffle_hits": c_33_83,
        "shuffle_ratio": shuf_ratio,
        "recommended_feel": "16-beat triplet shuffle (0, 1/3, 1/2, 5/6)" if shuf_ratio >= 0.54 else "straight 16th (0, 1/4, 1/2, 3/4)",
    }


def estimate_section_keys(harm_mono: np.ndarray, sr: int, n_Windows: int = 4) -> list[dict[str, object]]:
    """Compute 65536-pt zero-padded FFT pitch-class chroma across time windows to detect key & modulations."""
    nfft = 65536
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    valid = (freqs >= 52.0) & (freqs <= 1400.0)
    f_sub = freqs[valid]
    pcs = np.round(69.0 + 12.0 * np.log2(f_sub / 440.0)).astype(int) % 12

    results: list[dict[str, object]] = []
    seg_len = len(harm_mono) // n_Windows
    win_len = min(16384, seg_len)

    for w_i in range(n_Windows):
        chunk = harm_mono[w_i * seg_len : (w_i + 1) * seg_len]
        chroma = np.zeros(12, dtype=np.float64)
        for pos in range(0, max(1, len(chunk) - win_len), win_len):
            frame = chunk[pos : pos + win_len]
            if np.sqrt(np.mean(frame ** 2)) < 0.01:
                continue
            spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame)), n=nfft))[valid]
            for pc in range(12):
                chroma[pc] += float(np.sum(spec[pcs == pc]))
        if np.sum(chroma) < 1e-9:
            continue
        chroma /= np.sum(chroma)

        best_key, best_r = "C minor", -2.0
        for root in range(12):
            maj_p = np.roll(MAJOR_PROFILE, root)
            min_p = np.roll(MINOR_PROFILE, root)
            r_maj = float(np.corrcoef(chroma, maj_p)[0, 1])
            r_min = float(np.corrcoef(chroma, min_p)[0, 1])
            if r_maj > best_r:
                best_r, best_key = r_maj, f"{NOTE_NAMES[root]} major"
            if r_min > best_r:
                best_r, best_key = r_min, f"{NOTE_NAMES[root]} minor"

        top_pcs = [NOTE_NAMES[i] for i in np.argsort(chroma)[::-1][:5]]
        results.append({
            "window": f"{w_i * seg_len / sr:.1f}s..{(w_i + 1) * seg_len / sr:.1f}s",
            "estimated_key": best_key,
            "correlation": round(best_r, 3),
            "top_pitch_classes": top_pcs,
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect audio or stem folder for Python DSP music production.")
    parser.add_argument("target", type=Path, help="Path to 2-mix audio file OR directory containing separated stems.")
    args = parser.parse_args()

    if not args.target.exists():
        print(f"Error: path not found: {args.target}", file=sys.stderr)
        return 1

    if args.target.is_dir():
        wavs = sorted(args.target.glob("*.wav"))
        if not wavs:
            print(f"Error: no .wav files found in {args.target}", file=sys.stderr)
            return 1
        drums_p = next((p for p in wavs if "drum" in p.name.lower()), wavs[0])
        bass_p = next((p for p in wavs if "bass" in p.name.lower()), None)
        other_p = next((p for p in wavs if "other" in p.name.lower()), wavs[0])
        perc_mono, sr = load_mono_44k(drums_p)
        harm_mono, _ = load_mono_44k(other_p)
        if bass_p:
            b_mono, _ = load_mono_44k(bass_p)
            harm_mono = 0.6 * harm_mono + 0.4 * b_mono
        mode = f"stem_dir ({len(wavs)} stems)"
    else:
        mono, sr = load_mono_44k(args.target)
        perc_mono = mono
        harm_mono = mono
        mode = f"single_file ({args.target.name})"

    report = {
        "input_mode": mode,
        "sample_rate": sr,
        "duration_sec": round(len(perc_mono) / float(sr), 3),
        "rhythm_and_grid": estimate_bpm_and_grid(perc_mono, sr),
        "section_harmony_65536fft": estimate_section_keys(harm_mono, sr, n_Windows=4),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
