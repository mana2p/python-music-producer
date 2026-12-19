# ミキシング・マスタリング・最終検証リファレンス

Python（`numpy` / `scipy`）の 64-bit float DSP によるミキシング・レストア・マスタリング・検証の汎用ガイド。
**Python DSP 合成曲**と、**分離ステム（Suno / UVR / Demucs）＋差し替えボーカル（RVC / Synthesizer V）**の両方のワークフローで使えるよう、入力種別ごとの分岐・位相修復・分離ノイズ除去・減算EQ・ダイナミクス・空間系・BS.1770-4 マスタリングまでを体系化する。

## 目次
1. [ワークフロー分岐とミックス前診断（Pre-Mix Audit）](#1-ワークフロー分岐とミックス前診断pre-mix-audit)
2. [位相相関診断と安全な修復（逆相ステム対処フロー）](#2-位相相関診断と安全な修復逆相ステム対処フロー)
3. [分離ステム・AI差し替えボーカルのレストア＆音質補正](#3-分離ステムai差し替えボーカルのレストア音質補正)
4. [汎用・減算ミキシング設計（EQ・ダイナミクス・空間系）](#4-汎用減算ミキシング設計eqダイナミクス空間系)
5. [汎用マスタリングチェーン（BS.1770-4 Gated LUFS・4x True Peak リミッター）](#5-汎用マスタリングチェーンbs1770-4-gated-lufs4x-true-peak-リミッター)
6. [完了前の2段階検証（自動数値ゲート ＋ 7項目実聴チェックリスト）](#6-完了前の2段階検証自動数値ゲート--7項目実聴チェックリスト)

---

## 1. ワークフロー分岐とミックス前診断（Pre-Mix Audit）

| 項目 | A. Python DSP 合成ステム | B. 分離ステム ＋ 差し替えボーカル（RVC等） |
| :--- | :--- | :--- |
| **サンプルレート / 出力** | プロジェクト設計値（`44.1` / `48 kHz`） | **入力ネイティブ SR を維持**（不要なリサンプリングを避ける）。内部 `float64`、書き出し `24-bit PCM WAV` |
| **元残響の有無** | ドライ（空間設計をゼロから構築） | **すでに元残響が混入**していることが多い。追加リバーブは控えめ・短RT60から開始する |
| **位相・L/Rバランス** | 合成時に制御済み | ステレオ化や分離処理由来の**逆相（負相関）・片側寄り**が頻発する。必ず事前計測する |
| **ノイズ・ブリード** | 折り返し雑音・IMDに注意 | 非歌唱部の漏れ、末尾ポップバースト、ドラム隙間の高域チリチリ／プチプチへの対処が必須 |
| **サイドチェイン検出** | 発音時刻リスト `kick_times_sec` から精密生成 | ドラムステムの低域（`<110 Hz`）を検出信号に用いるオーディオ駆動ダッキング |
| **リバーブ初期値** | 2バス分離（Dry Riff `wet ~0.10` / Lush `wet ~0.22`） | 短RT60（Room `~0.32s`, Plate `~1.05s`, Hall `~1.50s`）・低送り量（`3–8%`）から開始 |

### ミックス前の必須チェック5項目
処理を書く前に、全トラックを実聴しつつ以下の数値を必ず計測する：
1. **尺の一致と 1 ms 包絡相互相関（タイムアラインメント）**:
   - リードボーカルとコーラス／オケの尺が数十 ms 異なる場合、`300–3500 Hz` バンドパス後の 1 ms RMS 包絡で相互相関を取る。
   - 最適ラグが `±3 ms` 以内なら「頭ズレなし・末尾無音長のみの差」と判断し、末尾ゼロパディングでサンプル長を揃える。
2. **末尾の分離ポップ・グリッチ確認**:
   - AI分離ステムは最終 50–100 ms に `-20〜-15 dBFS` 級のバーストノイズが乗ることがある。最終和音の自然減衰点を 0.2 s 刻みで確認し、その直後に滑らかなコサインフェードアウトをかけて以降を無音化する（リバーブにノイズを食わせないよう、**各トラックの処理前**に実施する）。
3. **L/R 偏り（バランス）確認**:
   - 中心に据えるべきピアノやベースに `±0.4 dB` 以上の偏りがある場合はセンタリング補正する。
4. **セクション別 RMS タイムライン**:
   - 5 秒刻み等で全トラックの RMS 推移を出し、イントロ／Aメロ／Bメロ／サビ／落ちサビ／アウトロの境界と極端に小さいステム（例：Strings `-38 dBFS`）を把握する。
5. **帯域別エネルギー棚卸し**:
   - `Sub<60` / `Bass 60–150` / `LoMid 150–400` / `Mid 400–1.5k` / `HiMid 1.5–4k` / `Pres 4–8k` / `Air 8–16k` の比率を見て、濁り帯域（`150–400 Hz` 過多）や倍音・エア欠落（`400 Hz` 以上の Bass、`>10–14 kHz` の RVC 急減衰）を特定する。

---

## 2. 位相相関診断と安全な修復（逆相ステム対処フロー）

負の L/R 相関係数（目安 `< 0.0`、特に `< -0.25`）を放置すると、モノラル再生やスマホスピーカーで音が消失・中抜けする。ただし**盲目的な R 極性反転は他ステムとの干渉で音痩せを招く**ため、必ず以下の2段階診断を行う：

1. **帯域別 L/R 相関と遅延ラグ計測**: `60–250`, `250–1k`, `1k–4k`, `4k–12k Hz` の各相関と `±50 ms` 相互相関ピークラグを確認する（Haas遅延か純粋な極性反転/Mid-Side過強調かを判別）。
2. **他主要ステムとの交差相関（`LL`, `RR`, `LR`, `RL`）と合算テスト**:
   - 例：Keyboard と対象ステムの `LL / RR` 相関および「通常合算 vs R反転合算のモノラル RMS」を比較する。

| 診断結果 | 安全な修復手法 | 理由 |
| :--- | :--- | :--- |
| **他ステムと同相成分がある**<br>（例：`LL=+0.30, RR=+0.30`、R反転でモノラル合算が悪化） | **極性反転は禁止**。<br>**M/S 幅制御**（Side HPF `220 Hz`, `Mid * 1.15–1.20`, `Side * 0.50–0.65`）で正相（`+0.15..+0.40`）へ補正 | 共通成分（分離漏れや同期アンビエンス）を逆相キャンセルさせずにモノラル互換性を確保できる |
| **他ステムとほぼ無相関で Side が過大**<br>（例：`LL=+0.07, RR=+0.07`, L/R `Corr=-0.65`、R反転でモノラル合算が維持・改善） | **Rチャンネル極性反転**で正相救出（`+0.45..+0.65` 付近）し、必要に応じて軽い M/S バランス調整＋空間系でステレオ幅を再構築 | 逆相成分そのものを正相へ戻せるため、中抜けとコムフィルタリングを抑えられる |

---

## 3. 分離ステム・AI差し替えボーカルのレストア＆音質補正

### 共通基盤：減算型クロスオーバーとブロックレート・エンベロープ平滑
帯域分割処理（ディエッサー、ベース倍音励起、ドラム低中域限定パラレルコンプ、ハイバンド・エキスパンダー等）は、合算誤差ゼロの減算型クロスオーバー `low = butter_lpf(x, fc); high = x - low` を使う。ダイナミクスのアタック/リリース平滑は `0.5–2.0 ms` ホップのレベル検出へ適用してサンプル単位に線形補間すると、Python でも高速かつクリックノイズなく動作する。

### 3.1 非歌唱・無音部ブリード抑圧（下方エキスパンダー）
- Backing Vocals / Guitar / Strings 等の無音・隙間区間に残る分離漏れ（`-55〜-40 dBFS`）へ、ハードゲートではなく**滑らかな下方エキスパンダー**（閾値 `-48〜-44 dBFS`, ratio `2.4–2.8`, 最大減衰 `16–20 dB`, release `140–180 ms`）を適用する。

### 3.2 ドラム高域「チリチリ・プチプチ」3段レストア ＋ ロー/ミッド限定パラレルコンプ
AI分離ドラムの高域ノイズは主に「①ドラム隙間の他楽器高域アタック漏れ」「②`1–4 ms` の孤立スパイク」「③シンバル裏の粒状ミュージカルノイズ」の3種が混在する。以下の順で対処する：

1. **帯域連動ハイバンド・エキスパンダー**:
   - `3.2 kHz` で減算分割し、**本体（`<3.2 kHz`）RMS** と **高域の持続成分（`50 ms` 移動 RMS）** の二重判定を行う。両方が閾値（例：`-44 dBFS` / `-42 dBFS`）未満の隙間だけ `>=3.2 kHz` を滑らかに減衰（最大 `24 dB`, release `190 ms`）。これにより単発のプチプチは落としつつ、シンバルの余韻やロールは保護する。
2. **L/R 独立・高域デクリッカー**:
   - `>=3.5 kHz` の `1 ms` ピークが周囲 `25 ms` 中央値より `9.5 dB` 以上突出した短時間スパイクを、低中域アタックがないフレームに限定して局所減衰する。
3. **穏やかな STFT デクラックル**:
   - `>=4 kHz` のみ Hann 窓 STFT（`nperseg=512, noverlap=384`）上で `3×5`（周波数×時間）中央値フィルタと比較し、突出した粒状ミュージカルノイズを元の位相を保ったままソフトに均す。`<4 kHz` は無加工のためキック・スネアのパンチを損なわない。
4. **ノイズ再増幅を避ける EQ・コンプ設計**:
   - 分離ドラムへのフルレンジ・パラレルコンプや `7–12 kHz` の強ブーストは、隙間の残渣を持ち上げる原因になる。**パラレルコンプは `<3.5 kHz` 帯域のみに限定**し、`7.5 kHz` 付近はフラット〜微カット、`16–17 kHz` で軽く LPF して不要な超高域ダストを丸める。

```python
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, istft, sosfilt, stft


def butter_lpf(x: np.ndarray, fc_hz: float, sr: int, order: int = 2) -> np.ndarray:
    sos = butter(order, fc_hz / (0.5 * sr), btype="lowpass", output="sos")
    return sosfilt(sos, x, axis=0)


def split_crossover(x: np.ndarray, fc_hz: float, sr: int, order: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Subtractive crossover: low + high == x."""
    low = butter_lpf(x, fc_hz, sr, order=order)
    return low, x - low


def _smooth_gr_db(target_gr_db: np.ndarray, hop_sr: float, attack_ms: float, release_ms: float) -> np.ndarray:
    atk_c = float(np.exp(-1.0 / max(1e-6, (attack_ms / 1000.0) * hop_sr)))
    rel_c = float(np.exp(-1.0 / max(1e-6, (release_ms / 1000.0) * hop_sr)))
    out = np.empty_like(target_gr_db)
    cur = 0.0
    for i, t in enumerate(target_gr_db):
        c = atk_c if t < cur else rel_c
        cur = c * cur + (1.0 - c) * t
        out[i] = cur
    return out


def _hop_level_db(sig: np.ndarray, sr: int, hop: int, mode: str = "rms") -> np.ndarray:
    n = sig.shape[0]
    pad = (-n) % hop
    if sig.ndim == 1:
        s = np.pad(sig, (0, pad)) if pad else sig
        fr = s.reshape(-1, hop)
        lvl = np.max(np.abs(fr), axis=1) if mode == "peak" else np.sqrt(np.mean(fr ** 2, axis=1))
    else:
        s = np.pad(sig, ((0, pad), (0, 0))) if pad else sig
        fr = s.reshape(-1, hop, 2)
        lvl = np.max(np.abs(fr), axis=(1, 2)) if mode == "peak" else np.sqrt(np.mean(fr ** 2, axis=(1, 2)))
    return 20.0 * np.log10(np.maximum(lvl, 1e-12))


def _interp_hop(gr_hop_db: np.ndarray, n_samples: int, hop: int) -> np.ndarray:
    centers = (np.arange(len(gr_hop_db), dtype=np.float64) + 0.5) * hop
    return np.interp(np.arange(n_samples, dtype=np.float64), centers, gr_hop_db)


def drum_bleed_highband_expander(
    stereo: np.ndarray,
    sr: int,
    split_hz: float = 3200.0,
    lo_thresh_db: float = -44.0,
    hi_sus_thresh_db: float = -42.0,
    max_atten_db: float = 24.0,
    attack_ms: float = 5.0,
    release_ms: float = 190.0,
) -> np.ndarray:
    """Reduce high-band bleed in drum gaps while protecting cymbal decays."""
    lo, hi = split_crossover(stereo, split_hz, sr, order=2)
    hop = max(32, int(round(sr * 0.002)))
    lo_db = _hop_level_db(lo, sr, hop, mode="rms")
    hi_pow = 10.0 ** (_hop_level_db(hi, sr, hop, mode="rms") / 10.0)
    hi_sus_db = 10.0 * np.log10(np.maximum(uniform_filter1d(hi_pow, size=25, mode="nearest"), 1e-12))

    gap_depth = np.minimum(np.maximum(0.0, lo_thresh_db - lo_db), np.maximum(0.0, hi_sus_thresh_db - hi_sus_db))
    gr_hop = _smooth_gr_db(-np.minimum(max_atten_db, gap_depth * 2.2), sr / hop, attack_ms, release_ms)
    gain = 10.0 ** (_interp_hop(gr_hop, stereo.shape[0], hop) / 20.0)
    return lo + hi * gain[:, None]


def declick_highband(
    stereo: np.ndarray,
    sr: int,
    split_hz: float = 3500.0,
    median_ms: float = 25.0,
    thresh_db: float = 9.5,
    max_atten_db: float = 22.0,
) -> np.ndarray:
    """Suppress short isolated high-band spikes when low/mid drum body is not attacking."""
    lo, hi = split_crossover(stereo, split_hz, sr, order=2)
    hop = max(16, int(round(sr * 0.001)))
    med_win = max(5, int(round(median_ms)) | 1)
    hi_out = np.empty_like(hi)
    for ch in range(2):
        lo_db = _hop_level_db(lo[:, ch], sr, hop, mode="peak")
        hi_db = _hop_level_db(hi[:, ch], sr, hop, mode="peak")
        hi_med = median_filter(hi_db, size=med_win, mode="nearest")
        lo_rise = lo_db - np.concatenate(([lo_db[0]], lo_db[:-1]))
        not_body = (lo_db < -34.0) | ((hi_db - lo_db > -6.0) & (lo_rise < 5.0))
        excess = hi_db - hi_med - thresh_db
        active = not_body & (excess > 0.0) & (hi_db > -48.0)
        target = np.zeros_like(hi_db)
        target[active] = -np.minimum(max_atten_db, excess[active] * 1.4)
        gr_hop = _smooth_gr_db(target, sr / hop, attack_ms=0.6, release_ms=8.0)
        hi_out[:, ch] = hi[:, ch] * (10.0 ** (_interp_hop(gr_hop, stereo.shape[0], hop) / 20.0))
    return lo + hi_out


def stft_highband_decrackle(
    stereo: np.ndarray,
    sr: int,
    lo_hz: float = 4000.0,
    nperseg: int = 512,
    noverlap: int = 384,
    ratio_thresh: float = 2.1,
    blend: float = 0.70,
) -> np.ndarray:
    """Softly smooth granular separation artifacts above lo_hz while keeping phase intact."""
    n = stereo.shape[0]
    out = np.empty_like(stereo)
    for ch in range(2):
        f, _, zxx = stft(stereo[:, ch], fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros")
        mag = np.abs(zxx)
        phase = zxx / np.maximum(mag, 1e-15)
        mask_f = f >= lo_hz
        sub = mag[mask_f, :]
        med = median_filter(sub, size=(3, 5), mode="nearest")
        cap = np.maximum(med * ratio_thresh, 1e-12)
        over = sub > cap
        sub_new = sub.copy()
        sub_new[over] = (1.0 - blend) * sub[over] + blend * cap[over]
        mag_new = mag.copy()
        mag_new[mask_f, :] = sub_new
        _, rec = istft(mag_new * phase, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, boundary=True)
        out[:, ch] = rec[:n]
    return out
```

### 3.3 倍音欠如ベースの補完（帯域分割パラレル非対称サチュレーション）
- 分離ベースは `60–150 Hz` に集中し、`400 Hz` 以上の倍音が抜けていることが多い。
- サブロー（`<160 Hz`）は無加工でモノラルに保ったまま、`160 Hz–2.2 kHz` 帯域のみを非対称ソフトサチュレーション（`tanh(x * drive + 0.14) - tanh(0.14)`）して `25–35%` パラレルブレンドすると、2次/3次倍音が補われて小型スピーカーでも音程が追いやすくなる。

### 3.4 RVC / AI 差し替えボーカルの統合チェーン
RVC 変換ボーカルは「完全デュアルモノ（`Corr=1.0`）・ドライ・生レベル過大・`250–500 Hz` 箱鳴り・`>14 kHz` 急減衰・`5–9 kHz` 金属的歯擦音」という特徴を持ちやすい。標準チェーン：
1. **入力ゲインステージング**: オケと整合する ActiveRMS（目安 `-24 dBFS` 前後）へトリム。
2. **HPF＋減算EQ**: `90–100 Hz` HPF → `280–320 Hz (-2.5..-3.5 dB)` 箱鳴り除去 → `600 Hz` 付近微調整。
3. **プレゼンス＆エア補正**: `3.0–3.5 kHz (+1.2..+1.8 dB)` → `10–11 kHz (+2.0..+2.5 dB)` High Shelf（ボコーダーで落ちた高域を補う）。
4. **減算クロスオーバー分割ディエッサー**: `5.2–9.5 kHz` のみ動的制御（最大 `5.0–5.5 dB` GR）。
5. **2段シリアルコンプ**:
   - 1段目（FET風ピーク制御）: `attack 4 ms / release 65 ms / ratio 3.0–3.5:1`（サビのベルト音で `5–6 dB` GR 程度、過圧縮を避ける）。
   - 2段目（Opto風レベラー）: `attack 25 ms / release 220 ms / ratio 2.2:1`（`1.5–2.5 dB` GR で均す）。
6. **空間統合**: デュアルモノ特有の張り付きを和らげるため、ごく薄いステレオ初期反射（`11–43 ms` マルチタップ）＋短〜中程度のプリディレイ付きプレート（`pre-delay ~32 ms`）でオケへ馴染ませる。

---

## 4. 汎用・減算ミキシング設計（EQ・ダイナミクス・空間系）

### IMD（相互変調歪み／「バリバリ音」）を防ぐ原則
- 各トラックで強い `tanh` サチュレーションやレゾナントEQブーストを重ね掛けすると、和音・シンバル・ボーカルが重なるサビで和周波・差周波の **相互変調歪み（IMD）** が発生する。
- 基本は **HPF による不要帯域整理 ＋ 減算 Peaking EQ（濁り `250–400 Hz`、耳障り `2.0–3.5 kHz` の整理）** を優先する。

### 役割別・減算 EQ ＆ ダイナミクス基準マップ

| パート / 役割 | HPF / LPF | 主な減算・補正 EQ（目安） | ダイナミクス / 定位メモ |
| :--- | :--- | :--- | :--- |
| **Lead Vocal** | HPF `90–100 Hz` | `290 Hz (-3 dB)`, `620 Hz (-1.2 dB)`, `3.2 kHz (+1.5 dB)`, `10.5 kHz (+2 dB)` | 減算分割ディエッサー ＋ FET/Opto 2段コンプ。中央定位 |
| **Backing Vocals** | HPF `220–240 Hz` / LPF `10.5 kHz` | `300 Hz (-4..-4.5 dB)`, Mid `2.4 kHz (-2.5 dB)` | 下方エキスパンダー。M/S は正相維持（例：`Mid -2 dB / Side +0.8 dB`） |
| **Kick / Drums** | HPF `30–34 Hz`（分離時は LPF `16.5 kHz`） | `62–92 Hz (+1.2..+2.8 dB)`, `255–340 Hz (-3..-3.8 dB)`, `3.2–3.5 kHz (+2 dB)` | `<100 Hz` モノラル化。分離時はパラレルコンプを `<3.5 kHz` 限定 |
| **Bass** | HPF `32–36 Hz`（Mid用 `105–160 Hz`） | `260 Hz (-2 dB)`, `520 Hz (-2 dB)`, `750 Hz–1.2 kHz (+1.5..+2.4 dB)` | `<150 Hz` モノラル化。キック駆動の低域サイドチェイン（最大 `2.8–3.0 dB`） |
| **Harmonic Keys / Piano** | HPF `55–165 Hz`（LPF はジャンルで調整） | `350 Hz (-1.8 dB)`, 必要時 `2.8 kHz / 6.2 kHz` で打鍵復元 | ソロ・イントロ・落ちサビはオートメーションで `+1.5..+2.0 dB` |
| **Guitar** | HPF `115–360 Hz` / LPF `4.8–9.2 kHz` | `280 Hz (-3 dB)`, Mid `1.8 / 3.2 kHz (-1.8..-2.5 dB)` | 中央をリードへ譲り、分離時の逆相は M/S 幅制御で正相化 |
| **Brass / Riff** | HPF `185 Hz` | `480 Hz (+1.5..+2 dB)` でボディ補強 | タイトな短ルームでキレを維持 |
| **Strings / Pad** | HPF `220–280 Hz` / LPF `7.2–14 kHz` | `2.5 kHz (-2 dB)`（ボーカル帯域回避） | ワイド配置で中央を空ける。極小レベル時はゲイン＋セクション持ち上げ |
| **Reverb Return** | HPF `240–320 Hz` / LPF `5.5–7.5 kHz` | — | 残響の低域濁りと高域ヒスノイズを遮断 |

### サイドチェイン 2 方式
- **時刻リスト型（DSP 合成向け）**: `kick_times_sec` からダッキング包絡（attack `4 ms`, release `110–140 ms`）を生成し、Bass（`depth=0.40`）、和音バス（`0.36`）、リフバス（`0.22`）へ適用する。
- **オーディオ検出・低域限定型（生/分離ドラム向け）**: ドラムステムを `110 Hz` LPF したピーク包絡で、Bass の **`<150 Hz` 低域のみ**を最大 `2.8–3.0 dB`（attack `3 ms`, release `85 ms`）ダッキングし、中域のベースライン音程感を保つ。

### ボーカルポケット 2 方式（Full 版 & Inst 版の同時生成）
- **静的 M/S ボーカルポケット**: カラオケバスの Mid のみ `1.9 kHz (-2.0 dB)`, `320 Hz (-1.2 dB)` をカットし、Side は無加工で残す。
- **動的 Mid ボーカルポケット（推奨）**: リードボーカルの `250–4500 Hz` RMS 包絡を検出器にし、**歌唱中のみ**オケの Mid `1.4–3.4 kHz` を減算クロスオーバーで最大 `1.8 dB` だけダッキングする。間奏やイントロは一切削られず、Inst 版はポケット前のバスをそのままマスタリングできる。

### 空間系・リバーブ設計とセクションオートメーション
- **DSP 合成音源（ドライ）**: Dry Riff Bus（`room_size=0.58, wet=0.10`）と Lush Harmonic Bus（`room_size=0.76, wet=0.22`）の 2 バスに分離する。
- **分離ステム（元残響あり）**: 追加リバーブを盛ると輪郭がぼやけやすいため、**短めの RT60（Room `0.32s` / Plate `1.05s` / Hall `1.50s`）かつ低い送り量（`3–8%`）**から始め、必要に応じて足す。
- **セクションオートメーション**: 段差が出ないよう `1.5–2.5 s` のコサイン遷移で、サビでのリードボーカル lift（`+1.0..+1.6 dB`）、イントロ/落ちサビでのピアノ lift（`+1.8 dB`）、サビでのストリングス bloom などを付与する。

---

## 5. 汎用マスタリングチェーン（BS.1770-4 Gated LUFS・4x True Peak リミッター）

### 用途別ターゲット LUFS / Limiter GR ガイド

| ターゲット用途 | 目安 LUFS（Full） | 目安 LUFS（Inst） | True Peak 天井 | リミッター最大 GR 目安 | 特徴 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ダイナミクス重視 / 配信基準** | `-14.0 LUFS` | `-14.5 LUFS` | `-1.0 dBTP` | `1.5–3.5 dB` | 生演奏・バラード・ダイナミックレンジ保持 |
| **バランス重視 ロック / ポップス** | **`-12.5 LUFS`** | **`-13.0 LUFS`** | `-1.0 dBTP` | `3.5–5.0 dB` | トランジェントの立体感と聴感音圧を両立 |
| **音圧重視 J-Rock / ダンス** | `-10.5 LUFS` | `-11.2 LUFS` | `-1.0 dBTP` | `5.0–7.0 dB` | 高いエネルギー密度。IMD・アタック潰れに注意 |

### トゥルーピークリミッターの注意点
曲全体の最後に `out *= ceiling / true_peak` のような一律ゲイン下げを行うと、単発 `0.5 ms` のインターサンプルピークだけで曲全体の音量が `-1.5 dB` 落ちる。**ルックアヘッド GR ＋ 4倍オーバーサンプリング領域での局所ソフトニー制御**で微小ピークのみ丸めてからダウンサンプリングする。

### 44.1 / 48 kHz 両対応・64-bit マスタリング実装例

```python
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt


def biquad_peaking(x: np.ndarray, fc_hz: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return x
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc_hz / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / (2.0 * q)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cosw, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cosw, 1.0 - alpha / a
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, x, axis=0)


def biquad_shelf(x: np.ndarray, fc_hz: float, gain_db: float, sr: int, high: bool = True, slope: float = 0.707) -> np.ndarray:
    if abs(gain_db) < 1e-6:
        return x
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc_hz / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / 2.0 * np.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    two_sq = 2.0 * np.sqrt(a) * alpha
    if high:
        b0 = a * ((a + 1.0) + (a - 1.0) * cosw + two_sq)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw)
        b2 = a * ((a + 1.0) + (a - 1.0) * cosw - two_sq)
        a0 = (a + 1.0) - (a - 1.0) * cosw + two_sq
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cosw)
        a2 = (a + 1.0) - (a - 1.0) * cosw - two_sq
    else:
        b0 = a * ((a + 1.0) - (a - 1.0) * cosw + two_sq)
        b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cosw)
        b2 = a * ((a + 1.0) - (a - 1.0) * cosw - two_sq)
        a0 = (a + 1.0) + (a - 1.0) * cosw + two_sq
        a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cosw)
        a2 = (a + 1.0) + (a - 1.0) * cosw - two_sq
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, x, axis=0)


def biquad_hpf(x: np.ndarray, fc_hz: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * np.pi * fc_hz / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / (2.0 * q)
    b0, b1, b2 = (1.0 + cosw) * 0.5, -(1.0 + cosw), (1.0 + cosw) * 0.5
    a0, a1, a2 = 1.0 + alpha, -2.0 * cosw, 1.0 - alpha
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return sosfilt(sos, x, axis=0)


def butter_hpf(x: np.ndarray, fc_hz: float, sr: int, order: int = 2) -> np.ndarray:
    sos = butter(order, fc_hz / (0.5 * sr), btype="highpass", output="sos")
    return sosfilt(sos, x, axis=0)


def measure_lufs(stereo: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770-4 gated integrated loudness (400 ms blocks, 75% overlap)."""
    kw = biquad_hpf(biquad_shelf(stereo, 1681.97445, 3.99984, sr, high=True, slope=0.707175), 38.13547, 0.500327, sr)
    win, hop = int(round(0.400 * sr)), int(round(0.100 * sr))
    if kw.shape[0] < win:
        return float(-0.691 + 10.0 * np.log10(max(float(np.mean(kw[:, 0] ** 2 + kw[:, 1] ** 2)), 1e-12)))
    pw = kw[:, 0] ** 2 + kw[:, 1] ** 2
    cs = np.concatenate(([0.0], np.cumsum(pw)))
    starts = np.arange(0, kw.shape[0] - win + 1, hop)
    block_ms = (cs[starts + win] - cs[starts]) / float(win)
    block_l = -0.691 + 10.0 * np.log10(np.maximum(block_ms, 1e-12))
    abs_mask = block_l > -70.0
    if not np.any(abs_mask):
        return -70.0
    rel_thresh = -0.691 + 10.0 * np.log10(float(np.mean(block_ms[abs_mask]))) - 10.0
    rel_mask = abs_mask & (block_l > rel_thresh)
    if not np.any(rel_mask):
        rel_mask = abs_mask
    return float(-0.691 + 10.0 * np.log10(max(float(np.mean(block_ms[rel_mask])), 1e-12)))


def glue_compressor(
    stereo: np.ndarray,
    sr: int,
    thresh_db: float = -16.0,
    ratio: float = 2.0,
    attack_ms: float = 22.0,
    release_ms: float = 120.0,
    knee_db: float = 6.0,
    makeup_db: float = 0.8,
) -> tuple[np.ndarray, float]:
    """Stereo-linked soft-knee glue compressor (1 ms block rate)."""
    hop = max(16, int(round(sr * 0.001)))
    lvl_db = _hop_level_db(stereo, sr, hop, mode="rms")
    half_k = 0.5 * knee_db
    diff = lvl_db - thresh_db
    over = np.zeros_like(lvl_db)
    in_k = (diff > -half_k) & (diff < half_k)
    over[diff >= half_k] = diff[diff >= half_k]
    over[in_k] = ((diff[in_k] + half_k) ** 2) / (2.0 * knee_db)
    gr_hop = _smooth_gr_db(-over * (1.0 - 1.0 / ratio), sr / hop, attack_ms, release_ms)
    gain = 10.0 ** ((_interp_hop(gr_hop, stereo.shape[0], hop) + makeup_db) / 20.0)
    return stereo * gain[:, None], float(-np.min(gr_hop))


def true_peak_limiter(stereo: np.ndarray, sr: int, ceiling_db: float = -1.0) -> tuple[np.ndarray, float]:
    """4x oversampled lookahead True Peak limiter with local soft knee."""
    ceiling = 10.0 ** (ceiling_db / 20.0)
    up_l = resample_poly(stereo[:, 0], 4, 1)
    up_r = resample_poly(stereo[:, 1], 4, 1)
    up_abs = np.maximum(np.abs(up_l), np.abs(up_r))
    pad = (-len(up_abs)) % 4
    block_peak = (np.pad(up_abs, (0, pad)) if pad else up_abs).reshape(-1, 4).max(axis=1)[: stereo.shape[0]]

    look = max(1, int(round(0.0045 * sr)))
    peak_env = maximum_filter1d(block_peak * 1.03, size=2 * look + 1)
    alpha_r = float(np.exp(-1.0 / max(1.0, 0.060 * sr)))
    smooth_peak = np.maximum(peak_env, lfilter([1.0 - alpha_r], [1.0, -alpha_r], peak_env))
    raw_gain = np.minimum(1.0, ceiling / np.maximum(smooth_peak, 1e-9))
    gain = np.minimum(raw_gain, uniform_filter1d(raw_gain, size=max(3, int(0.0022 * sr))))
    max_gr_db = float(-20.0 * np.log10(max(float(np.min(gain)), 1e-9)))

    gain_up = np.repeat(gain, 4)[: len(up_l)]
    lim_l, lim_r = up_l * gain_up, up_r * gain_up
    knee = ceiling * 0.96
    for arr in (lim_l, lim_r):
        over = np.abs(arr) > knee
        if np.any(over):
            mag = np.abs(arr[over])
            arr[over] = np.sign(arr[over]) * (
                knee + (ceiling * 0.994 - knee) * np.tanh((mag - knee) / max(1e-6, ceiling - knee))
            )

    out = np.column_stack((resample_poly(lim_l, 1, 4)[: stereo.shape[0]], resample_poly(lim_r, 1, 4)[: stereo.shape[0]]))
    tp = float(max(np.max(np.abs(resample_poly(out[:, 0], 4, 1))), np.max(np.abs(resample_poly(out[:, 1], 4, 1)))))
    tp_db = 20.0 * np.log10(max(tp, 1e-12))
    if tp_db > ceiling_db - 0.02:
        out *= 10.0 ** ((ceiling_db - 0.03 - tp_db) / 20.0)
    return np.clip(out, -0.999, 0.999), max_gr_db


def apply_master_chain(
    stereo: np.ndarray,
    sr: int = 48000,
    target_lufs: float = -12.5,
    ceiling_db: float = -1.0,
    eq_low_db: float = -0.6,
    eq_mud_db: float = -0.9,
    eq_air_db: float = 1.6,
    eq_air_hz: float = 8500.0,
    glue_thresh_db: float = -21.0,
    glue_ratio: float = 2.0,
) -> tuple[np.ndarray, dict[str, float]]:
    x = butter_hpf(stereo, 28.0, sr, order=2)
    x = biquad_shelf(x, 85.0, eq_low_db, sr, high=False)
    x = biquad_peaking(x, 310.0, q=1.0, gain_db=eq_mud_db, sr=sr)
    x = biquad_shelf(x, eq_air_hz, eq_air_db, sr, high=True)
    x, glue_gr = glue_compressor(x, sr, thresh_db=glue_thresh_db, ratio=glue_ratio)

    # 20% parallel soft saturation: preserves 80% clean transients
    x = 0.80 * x + 0.20 * (np.tanh(x * 1.15) / 1.15)

    # M/S mono-maker (<110 Hz) and subtle side air
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = butter_hpf(0.5 * (x[:, 0] - x[:, 1]), 110.0, sr, order=4)
    side = biquad_shelf(side, 8000.0, 0.8, sr, high=True)
    x = np.column_stack((mid + side, mid - side))

    gain_db = float(np.clip(target_lufs - measure_lufs(x, sr), -10.0, 18.0))
    out, lim_gr = true_peak_limiter(x * (10.0 ** (gain_db / 20.0)), sr=sr, ceiling_db=ceiling_db)
    err = target_lufs - measure_lufs(out, sr)
    if abs(err) > 0.15:
        gain_db = float(np.clip(gain_db + err * 1.1, -10.0, 20.0))
        out, lim_gr = true_peak_limiter(x * (10.0 ** (gain_db / 20.0)), sr=sr, ceiling_db=ceiling_db)

    return out, {"glue_max_gr_db": glue_gr, "limiter_max_gr_db": lim_gr, "lufs": measure_lufs(out, sr)}


def write_wav_24bit(path: str | Path, stereo: np.ndarray, sr: int = 48000) -> None:
    """Write float64 stereo array to 24-bit PCM WAV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(stereo, -1.0, 8388607.0 / 8388608.0)
    u32 = np.round(x * 8388607.0).astype("<i4").reshape(-1).view(np.uint32)
    packed = np.empty((u32.size, 3), dtype=np.uint8)
    packed[:, 0] = u32 & 0xFF
    packed[:, 1] = (u32 >> 8) & 0xFF
    packed[:, 2] = (u32 >> 16) & 0xFF
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(int(sr))
        wf.writeframes(packed.tobytes())
```

---

## 6. 完了前の2段階検証（自動数値ゲート ＋ 7項目実聴チェックリスト）

### Stage 1: 自動数値検証（`scripts/verify_master.py` またはプロジェクト固有 `verify_mix.py`）
- フォーマット（ネイティブ SR `44.1 / 48 kHz`, Stereo 2ch, `24-bit PCM`）・曲長一致
- クリップサンプル数 `0`（`|x| >= 0.999` がゼロ）
- サンプルピーク `-2.0 .. -0.8 dBFS`、4x True Peak `<= -0.95 dBTP`
- Integrated LUFS がターゲット許容範囲内（例：`-12.5 LUFS` 指定なら `-13.2 .. -11.8`）
- **Full 版と Inst 版で帯域比基準を分ける**：
  - ボーカル（`250–4kHz`・`4–16kHz` 主体）が抜けた Inst 版は相対的に Low 比が上がり High 比が下がる。Inst 版のためだけに過剰な高域ブーストを入れると、せっかく抑えた分離ノイズ（チリチリ）まで再増幅してしまう。
  - 目安：Full 版 `Low 18%..62%`, `Mid 25%..65%`, `High 2.0%..20%` ／ Inst 版 `Low 18%..68%`, `Mid 25%..65%`, `High 1.2%..20%`
- **位相相関**: 全体 `+0.25 .. +0.88` に加え、主要セクション（サビ1・サビ2・落ちサビ等）で正相関（`> +0.15`）かつモノラル潰れなし（`< +0.96`）
- **末尾無音検証**: 最終フェード完了後〜末尾の最大ピークが `<= -90 dBFS`（分離ポップバースト残存ゼロ）

### Stage 2: マルチモーダル実聴監査（7項目ゲート）
MP3 を `read_file` で読み込み、ミキシングエンジニアの耳で以下を確認する：
1. **表拍・裏拍の一致**: スネア／クラップが意図した拍（2・4拍、ハーフタイム、倍テン等）に正確に乗っているか。
2. **調性と和音の協和**: ボーカル（またはメロディ）とベース・コードが半音ズレや不協和音を起こしていないか。
3. **リズム感の統一**: ドラム・ベース・ギター・歌の間でシャッフル／ストレート混在のフラムがないか。
4. **ブレイク・末尾のノイズ有無**: サビ前のキメや曲末に分離漏れ・ポップバーストが鳴り残っていないか。
5. **位相感・ステレオイメージ**: ギターやストリングスがモノラル化しても中抜け・コムフィルタ感なく自然に広がっているか。
6. **歯擦音・分離ノイズ・異音チェック**: RVC ボーカルの「さ・し・す・つ」刺さり、ドラム隙間のチリチリ・プチプチ、シンバル裏の過度なザラつき、合成ベースのクリック音やピッチ揺れがないか。
7. **トゥッティ（サビ最大音量部）のクリーンさ**: 最大音量部でバリバリした IMD 歪みやリミッターの過度なポンピングが発生していないか。
