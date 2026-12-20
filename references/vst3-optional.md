# オプション：ローカル VST3 音源・エフェクト連携ガイド

`python-music-producer` の標準構成は **軽量な Pure Python（`numpy` / `scipy`）のみ** で完結する設計。
Surge XT・FluidSynth・大型フリーサウンドバンクの導入やオリジナル器楽曲のサンプル音源レンダリングは、別スキル `music-production` に任せる。

このドキュメントは、**ユーザーの環境にすでに VST3 音源やエフェクト（例：ドラム音源、ベース音源、Kontakt、アンプシミュレータ、リバーブ、テープサチュレータ等）がインストールされている場合のみ**、オプションで活用するための最小ブリッジパターンを示す。

## 目次
1. [利用方針（Pure Python 標準 vs VST3 オプション）](#1-利用方針pure-python-標準-vs-vst3-オプション)
2. [DawDreamer による最小 VST3 ブリッジ](#2-dawdreamer-による最小-vst3-ブリッジ)
3. [pedalboard による軽量 VST3 エフェクト適用](#3-pedalboard-による軽量-vst3-エフェクト適用)
4. [Windows 環境での運用チェックポイント](#4-windows-環境での運用チェックポイント)

---

## 1. 利用方針（Pure Python 標準 vs VST3 オプション）

- **デフォルト**: `numpy` / `scipy` の DSP 合成と `references/mixing-and-mastering.md` の 64-bit DSP チェーンのみで完結させる。
- **VST3 を使う条件**: 環境に `.vst3` が存在し、かつユーザーが生楽器らしい質感や手持ちエフェクトを使いたいときだけ、該当パートやバスへ差し替える。
- **非対象**: Surge XT / Airwindows / CC0 サンプルバンクの自動ダウンロードは本スキルには含めない。それらが主役のオリジナル器楽曲制作は `music-production` スキルを使う。

---

## 2. DawDreamer による最小 VST3 ブリッジ

`dawdreamer` が仮想環境に入っている場合、MIDI ノート列からのオフライン音源レンダリングと、ステレオ NumPy 配列へのオフラインエフェクト適用をそのまま Python パイプラインへ組み込める。

```python
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np


def render_vst_instrument(
    vst_path: str,
    notes: list[tuple[int, int, float, float]],
    total_sec: float,
    sr: int = 48000,
    bpm: float = 120.0,
    state_path: Path | None = None,
) -> np.ndarray:
    """Render (midi, vel_1_127, t_sec, dur_sec) notes via a local VST3 instrument."""
    import dawdreamer as dd

    engine = dd.RenderEngine(sr, 512)
    engine.set_bpm(bpm)
    proc = engine.make_plugin_processor("inst", vst_path)

    if state_path is not None and state_path.exists():
        # Copy to pure-ASCII temp path: JUCE file loader can fail on non-ASCII paths on Windows
        with tempfile.NamedTemporaryFile(suffix=".state", delete=False) as tmp:
            tmp_state = Path(tmp.name)
        try:
            shutil.copy2(state_path, tmp_state)
            proc.load_state(str(tmp_state))
        finally:
            tmp_state.unlink(missing_ok=True)

    for midi, vel_i, t_sec, dur_sec in notes:
        if 0.0 <= t_sec < total_sec:
            proc.add_midi_note(
                int(np.clip(midi, 0, 127)),
                int(np.clip(vel_i, 1, 127)),
                float(t_sec),
                float(max(0.02, dur_sec)),
            )

    engine.load_graph([(proc, [])])
    engine.render(float(total_sec))
    out = engine.get_audio().T.astype(np.float64)
    if out.ndim == 1:
        out = np.column_stack((out, out))
    elif out.shape[1] > 2:
        out = out[:, :2]

    target_n = int(round(total_sec * sr))
    if len(out) < target_n:
        out = np.pad(out, ((0, target_n - len(out)), (0, 0)))
    return np.nan_to_num(out[:target_n], nan=0.0, posinf=0.0, neginf=0.0)


def apply_vst_effect(
    stereo: np.ndarray,
    vst_path: str,
    sr: int = 48000,
    wet: float = 1.0,
    bpm: float = 120.0,
) -> np.ndarray:
    """Process a stereo (N, 2) float array offline through a local VST3 effect."""
    import dawdreamer as dd

    n = stereo.shape[0]
    if n == 0 or float(np.max(np.abs(stereo))) < 1e-8:
        return stereo

    engine = dd.RenderEngine(sr, 512)
    engine.set_bpm(bpm)
    pb = engine.make_playback_processor("in", stereo[:, :2].T.astype(np.float32))
    fx = engine.make_plugin_processor("fx", vst_path)
    engine.load_graph([(pb, []), (fx, ["in"])])
    engine.render(n / float(sr))

    proc_out = engine.get_audio().T.astype(np.float64)[:n]
    if len(proc_out) < n:
        proc_out = np.pad(proc_out, ((0, n - len(proc_out)), (0, 0)))
    proc_out = np.nan_to_num(proc_out, nan=0.0, posinf=0.0, neginf=0.0)
    if wet >= 0.999:
        return proc_out
    return (1.0 - wet) * stereo[:, :2] + wet * proc_out
```

---

## 3. `pedalboard` による軽量 VST3 エフェクト適用

エフェクト差し替えだけであれば `pedalboard`（`load_plugin`）でも簡潔に扱える。

```python
import numpy as np


def apply_pedalboard_vst3(stereo: np.ndarray, vst_path: str, sr: int = 48000, wet: float = 1.0) -> np.ndarray:
    """Apply a local VST3 effect via Spotify pedalboard (optional dependency)."""
    from pedalboard import load_plugin

    plugin = load_plugin(vst_path)
    processed = plugin(stereo.T.astype(np.float32), sample_rate=float(sr)).T.astype(np.float64)
    if wet >= 0.999:
        return processed
    return (1.0 - wet) * stereo + wet * processed
```

---

## 4. Windows 環境での運用チェックポイント

- **非 ASCII パス回避**: DawDreamer 経由の JUCE `File` ローダは日本語フォルダを含む `.state` パスで読み込み失敗することがある。一時的に純 ASCII パスへコピーして読み込む。
- **事前プローブ**: 音源 VST3（特に Kontakt 系ライブラリ）を使う前に、短いテスト MIDI で「オクターブズレ」「ポリフォニー上限」「リリース長」を確認しておく。
- **クリーンギター × アンプシミュレータ**: 歪み系アンプ VST3 をカッティングやクリーンギターにそのまま通すと粒立ちが潰れやすい。`wet = 0.15〜0.25` 程度から試して確認する。
- **環境分離**: VST3 ホスト用の `.venv` は、GPU 採譜（`YourMT3+` / `tsumugi`）用 `.venv` と分けて運用すると依存衝突を防ぎやすい。
- **最終出力の検証**: VST3 経由のトラックでも、最後に `scripts/verify_master.py` の数値チェックと実聴チェックを通す。
