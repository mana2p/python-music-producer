# DSP シンセサイザー音源実装レシピ集

外部サンプル音源を使わず、`numpy` と `scipy` のみでエイリアシング（折り返し雑音）や人工的なチープさを抑えた楽器音を生成するためのDSP実装パターン集。

## 目次
1. [基本プリミティブ（PolyBLEP・RBJ Biquad・動的LPF・ADSR）](#1-基本プリミティブpolybleprbj-biquad動的lpfadsr)
2. [ドラム＆パーカッション（ローファイラジオモード・リムショット・シェイカー対応）](#2-ドラムパーカッションローファイラジオモードリムショットシェイカー対応)
3. [スラップ＆フィンガー・ファンクベース（サイン波クリック禁止）](#3-スラップフィンガーファンクベースサイン波クリック禁止)
4. [3管ビッグバンドホーン・ジャズピアノ・グロッケンシュピール・ファンクギター](#4-3管ビッグバンドホーンジャズピアノグロッケンシュピールファンクギター)
5. [ラジオ風ボーカルチョップ・表現力付きリード＆マルチハモリシンセ](#5-ラジオ風ボーカルチョップ表現力付きリードマルチハモリシンセ)

---

## 1. 基本プリミティブ（PolyBLEP・RBJ Biquad・動的LPF・ADSR）

素の `(2.0 * (t % 1.0) - 1.0)` によるノコギリ波や矩形波は高域で強い折り返し雑音を発生させ、ミックス全体のザラつき（デジタル臭さ）の原因になる。必ず `_poly_blep` で不連続点を補正する。

```python
import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
TWO_PI = 2.0 * np.pi

def midi_to_hz(midi: float | np.ndarray) -> float | np.ndarray:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))

def _clamp_freq(fc: float) -> float:
    return float(np.clip(fc, 10.0, SR * 0.48))

def _poly_blep(t: np.ndarray, dt: np.ndarray | float) -> np.ndarray:
    dt_safe = np.maximum(dt, 1e-6)
    y = np.zeros_like(t, dtype=np.float64)
    m1 = t < dt_safe
    if np.any(m1):
        x = t[m1] / (dt_safe[m1] if isinstance(dt_safe, np.ndarray) else dt_safe)
        y[m1] = x + x - x * x - 1.0
    m2 = t > (1.0 - dt_safe)
    if np.any(m2):
        x = (t[m2] - 1.0) / (dt_safe[m2] if isinstance(dt_safe, np.ndarray) else dt_safe)
        y[m2] = x * x + x + x + 1.0
    return y

def bl_saw(phase_cycles: np.ndarray, freq_hz: np.ndarray | float) -> np.ndarray:
    t = np.mod(phase_cycles, 1.0)
    dt = np.asarray(freq_hz, dtype=np.float64) / SR
    return (2.0 * t - 1.0) - _poly_blep(t, dt)

def bl_pulse(phase_cycles: np.ndarray, freq_hz: np.ndarray | float, duty: float = 0.5) -> np.ndarray:
    t = np.mod(phase_cycles, 1.0)
    dt = np.asarray(freq_hz, dtype=np.float64) / SR
    y = np.where(t < duty, 1.0, -1.0)
    y += _poly_blep(t, dt)
    y -= _poly_blep(np.mod(t + (1.0 - duty), 1.0), dt)
    return y

def butter_hpf(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, _clamp_freq(cutoff) / (0.5 * SR), btype="highpass", output="sos")
    return sosfilt(sos, sig, axis=0)

def butter_lpf(sig: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, _clamp_freq(cutoff) / (0.5 * SR), btype="lowpass", output="sos")
    return sosfilt(sos, sig, axis=0)

def _rbj_sos(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> np.ndarray:
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

def biquad_peaking(sig: np.ndarray, fc: float, q: float = 1.4, gain_db: float = 0.0) -> np.ndarray:
    if abs(gain_db) < 1e-4:
        return sig
    w0 = TWO_PI * _clamp_freq(fc) / SR
    a_amp = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    cosw = np.cos(w0)
    sos = _rbj_sos(1.0 + alpha * a_amp, -2.0 * cosw, 1.0 - alpha * a_amp,
                   1.0 + alpha / a_amp, -2.0 * cosw, 1.0 - alpha / a_amp)
    return sosfilt(sos, sig, axis=0)

def biquad_bpf(sig: np.ndarray, fc: float, q: float = 1.2) -> np.ndarray:
    w0 = TWO_PI * _clamp_freq(fc) / SR
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    cosw = np.cos(w0)
    return sosfilt(_rbj_sos(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cosw, 1.0 - alpha), sig, axis=0)

def dynamic_lpf_blend(sig: np.ndarray, env: np.ndarray, f_low: float, f_mid: float, f_high: float) -> np.ndarray:
    """Fast vectorized time-varying low-pass filter approximation via 3-band crossfade."""
    y_lo, y_md, y_hi = butter_lpf(sig, f_low, 2), butter_lpf(sig, f_mid, 2), butter_lpf(sig, f_high, 2)
    e = np.clip(env, 0.0, 1.0)[:, None] if sig.ndim == 2 else np.clip(env, 0.0, 1.0)
    w_lo = np.clip(1.0 - 2.0 * e, 0.0, 1.0)
    w_hi = np.clip(2.0 * e - 1.0, 0.0, 1.0)
    return w_lo * y_lo + (1.0 - w_lo - w_hi) * y_md + w_hi * y_hi
```

---

## 2. ドラム＆パーカッション（ローファイラジオモード・リムショット・シェイカー対応）

- **Kick**: 3段ピッチエンベロープ（`47 Hz` 基音 ＋ `150 Hz / 16ms` パンチ ＋ `680 Hz / 2.2ms` アタック）＋ `255 Hz (-3.8 dB)` ボックス感カット ＋ `2850 Hz` ビータークリックノイズ。
- **Lo-Fi モード（イントロ／アウトロ用）**: 単に音量を下げるのではなく、`210 Hz〜3600 Hz` バンドパスに加えて **`820〜1150 Hz` に `+2.5 dB` のラジオ筐体レゾナンス** を持たせ、ゲインを `0.76〜0.78` に保つことで、フィルタリングされていてもグルーヴが埋もれない。
- **Snare / Clap / Rim**:
  - フルスネアは2モード胴鳴り（`198 Hz` + `335 Hz`）＋ `430 Hz` カット ＋ L/R独立ステレオノイズスナッピー ＋ 時間差マルチタップクラップ（L: `0, 9, 18 ms` / R: `4.5, 13.5, 22 ms`）＋ `2550 Hz (-4.0 dB)` 耳障り帯域カット。
  - リムショット（`rim=True`）は `780 Hz + 1640 Hz` の短減衰ウッドトーン＋ `2400 Hz` BPFスナップ（Dメロ等のトライバル・ミニマル区間で有効）。
- **Hi-Hat & Shaker**:
  - ハイハットは非整数倍金属パルス4波（`317, 463, 683, 1019 Hz`）を12%混ぜたホワイトノイズを `6400–13600 Hz` に通すことで、単なる「サーッ」というノイズではない金属のシズル感を得る。
  - シェイカーは `5600–12800 Hz` バンドパスノイズにガウス型エンベロープ（ピーク `11〜15 ms`）をかけ、L/R（`±0.26`）に振って16分シャッフルで刻むと、中域を一切汚さずに倍テンの推進力を付加できる。

---

## 3. スラップ＆フィンガー・ファンクベース（サイン波クリック禁止）

**やってはいけないアンチパターン**:
フレット打弦音を表現しようとして `np.sin(2 * pi * 1900 * t) * exp(-t / 0.004)` のような高域サイン波を混ぜると、ベースが鳴るたびに「ピチュン！」という人工的なレーザー音／鳥の鳴き声のような異音が発生する。

**推奨レシピ**:
1. **モノラル・サブ基礎（`36–145 Hz`）**: 基音サイン波＋第2倍音（`0.22`）を `0.54` 程度の適度な比率に抑え、ローエンド過多（70%超）を防ぐ。
2. **ミッドの唸り（`105 Hz` 以上）**: 2倍音モジュレータの減衰FM波とデチューンPolyBLEP Sawをブレンドし、`185 Hz (+2.4 dB)` でジャズベースらしいコシを出し、`520 Hz (-2.2 dB)` でモコモコ感を抜く。
3. **自然なスラップ打弦トランジェント**:
   ```python
   rng_b = np.random.default_rng(midi * 37 + 11)
   clank_nz = biquad_bpf(rng_b.standard_normal(n), 1550.0, q=1.7) * np.exp(-t / 0.0040) * 0.075
   harm_snap = butter_lpf(butter_hpf(bl_saw(3.0 * f0 * t, 3.0 * f0), 900.0, 2), 2600.0, 2) * np.exp(-t / 0.013) * 0.085
   ```
   `4 ms` のバンドパス弦ノイズと `13 ms` の第3倍音Sawスナップを控えめ（`0.08` 前後）に足すことで、本物の金属フレット打弦感になる。

---

## 4. 3管ビッグバンドホーン・ジャズピアノ・グロッケンシュピール・ファンクギター

- **HornSectionSynth（3層ブラス）**:
  - トランペット（明るいPolyBLEP Saw）＋ アルトサックス（`duty=0.36` パルス波 ＋ `850 Hz` リードフォルマント）に加えて、**トロンボーン／バリトン層（高音ノートでは1オクターブ下の `LPF 1900 Hz` Saw）** を `0.24` 混ぜ、`480 Hz (+1.8 dB)` で胴鳴りを補う。これによりシンセブラス特有のペラペラ感が消える。
  - アタック頭 `12 ms` のわずかなピッチスクープ（`-1.8%`）と、フレーズ末尾のジャズ・フォールダウン（`fall=True` 時に後半で `-3.5` 半音指数降下）を入れると生管楽器のニュアンスが出る。
- **JazzPianoSynth**:
  - ハンマー打撃用の短減衰4倍音FM成分と、わずかにインハーモニック（`1.0, 2.0006, 3.0018`倍）な弦倍音を重ねる。
- **MagicBellSynth（グロッケンシュピール／鉄琴）**:
  - 金属棒の固有振動モードである **`f0`（持続 `260 ms`）＋ `2.756 * f0`（打撃ピン音 `28 ms`）＋ `2.0 * f0`（`100 ms`）** で合成する（ナイキスト超え防止のため `min(freq, SR * 0.44)` でクランプ）。Bメロの魔法感やサビフックの合いの手に効果的。
- **FunkGuitarSynth**:
  - カッティング和音は弦ごとに `2.5 ms` のストラム時間差をつけ、`duty=0.20` パルス＋Sawを `360 Hz` HPF → 減衰ワウLPF（`4800 -> 750 Hz`）＋ `2100 Hz` ピークに通す。
  - ブラッシング（`muted=True`）は音程を持たせず、`2350 Hz (Q=2.2)` バンドパスノイズを `13 ms` で急減衰させて「チャッ！」という歯切れを作る。
  - マリンバ／ウッドプラックは `f0`（`75 ms`）＋ アーチ削り第4倍音 `4.0 * f0`（`15 ms`）で木の粒立ちを出す。

---

## 5. ラジオ風ボーカルチョップ・表現力付きリード＆マルチハモリシンセ

- **VocalChopSynth（8bitファミコン化の回避）**:
  - 矩形波（`bl_pulse`）を強く混ぜたり、16分ごとに1オクターブ跳躍させたりすると8bitチップチューンに聴こえる。
  - **対策**: `±5.5 cent` デチューンした2本のPolyBLEP Saw ＋ 基音サイン波を音源とし、母音フォルマント3峰（`a/i/u/e/o` の `F1, F2, F3`、ただし `Q=1.8〜2.3` と穏やかにする）を通したあと、**`340 Hz〜3250 Hz` のビンテージラジオ帯域** に収め、アタックを `14 ms` と少し丸めることでリアルなサンプリング・ボーカルチョップになる。
- **VocalLeadSynth & Harmony**:
  - **主旋律（`vocal_note`）**: `legato=False` の持続音のみ音頭に `-26 cent`（`15 ms`）のピッチスクープを入れ、`110 ms` 遅れて立ち上がる `5.5 Hz`（`±11.5 cent`）のビブラートをかける。`legato=True`（メリスマ・スラー）ではスクープを切ってアタックを `16 ms` に緩め、クリックなしで滑らかに音程を繋ぐ。
  - **ハモリ・ダブル（`harmony_note`）**: 主旋律とぶつからないよう高域を `LPF 3700 Hz` に抑え、`1850 Hz (-1.5 dB)` を軽く引いた上で L/R（`±0.28〜0.35`）へパンニングすると、主旋律の後ろに立体的なコーラス壁が形成される。
