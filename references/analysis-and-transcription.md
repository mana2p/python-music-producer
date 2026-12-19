# 音源解析・倍精度グリッド・採譜リファレンス

このドキュメントでは、2ミックス音源・分離ステム（Demucs等）・Synthesizer V（`.svp`）・MIDIから、小節オフセット・倍精度グルーヴ・調性・コード進行・ドラム・ベース・ボーカルを正確に抽出するための手法と実装コードを示す。

## 目次
1. [小節頭オフセット（BAR1_START_SEC）と倍精度シャッフル判定](#1-小節頭オフセットbar1_start_secと倍精度シャッフル判定)
2. [65536点FFTクロマによる調性・転調解析と理論ボイシング](#2-65536点fftクロマによる調性転調解析と理論ボイシング)
3. [セクション別ドラム解析（ローファイイントロ漏れ対策含む）](#3-セクション別ドラム解析ローファイイントロ漏れ対策含む)
4. [5msベクトル化YIN（CMNDF）とベース採譜（キックサブ被り除去）](#4-5msベクトル化yincmndfとベース採譜キックサブ被り除去)
5. [ボーカル採譜・SVP/MIDI連携と日本語促音（cl）・長音（-）処理](#5-ボーカル採譜svpmidi連携と日本語促音cl長音-処理)

---

## 1. 小節頭オフセット（`BAR1_START_SEC`）と倍精度シャッフル判定

### なぜ `0..0.5s` の狭いオフセット探索は失敗するのか
楽曲冒頭には無音プリロールやピックアップのカウント（例：`0.49s` からの「Two!」）が入ることが多い。1拍周期（例：BPM 120なら `0.500s`）の中だけで位相を合わせると、4拍子の中の「2拍目」や「4拍目」を1小節1拍目と誤認し、曲全体で表拍と裏拍が反転する。

**手順**:
1. まず1ms分解能（`hop=44` @ `44.1kHz`）のオンセット包絡の自己相関から正確なBPM（小数第2位まで）と1拍内の位相 `beat_phase`（`0 <= beat_phase < BEAT_SEC`）を求める。
2. 次に候補 `t_cand = beat_phase + k * BEAT_SEC`（`k = 0..12`）のうち、**Aメロ頭・サビ頭・ブレイク明けドロップ頭などの大きな構造変化点が `t_cand + 4 * m * BEAT_SEC`（4拍子の小節頭）に `±3 ms` 以内で一致する値** を `BAR1_START_SEC` として確定する。

### ストレート16分 vs 16ビート3連シャッフルの判定とクオンタイズ
BPM 120 の楽曲でも、内部の細分化がストレート16分（`0.25, 0.75`拍）か、3連シャッフル（`1/3=0.333, 5/6=0.833`拍＝倍テン BPM 240 スウィング）かを必ず計測する。

```python
import numpy as np

def detect_subdivision_feel(onset_times_sec: np.ndarray, bar1_sec: float, beat_sec: float) -> dict[str, float]:
    """Compare onset density at straight 16ths (.25/.75) vs triplet shuffle (.333/.833)."""
    frac = np.mod((onset_times_sec - bar1_sec) / beat_sec, 1.0)
    c_straight = int(np.sum((np.abs(frac - 0.25) < 0.045) | (np.abs(frac - 0.75) < 0.045)))
    c_shuffle = int(np.sum((np.abs(frac - 1.0 / 3.0) < 0.045) | (np.abs(frac - 5.0 / 6.0) < 0.045)))
    ratio = c_shuffle / max(1, c_straight + c_shuffle)
    return {"straight_hits": c_straight, "shuffle_hits": c_shuffle, "shuffle_ratio": ratio}


def sw16(step16: float, shuffle: bool = True) -> float:
    """Convert 16th-note index (0..16) to beat offset in bar (0.0..4.0)."""
    if not shuffle:
        return step16 * 0.25
    i_step = int(round(step16))
    if abs(step16 - i_step) < 0.05:
        beat_idx = i_step // 4
        sub_map = (0.0, 1.0 / 3.0, 0.5, 5.0 / 6.0)
        return float(beat_idx) + sub_map[i_step % 4]
    return step16 * 0.25


def snap_to_musical_grid(
    t_sec: float,
    bar1_sec: float,
    beat_sec: float,
    shuffle: bool = True,
    allow_32nd: bool = False,
    strength: float = 1.0,
) -> float:
    """Snap timestamp to musical grid. Note: 5.0/6.0 MUST be included in shuffle candidates."""
    rel_beats = (t_sec - bar1_sec) / beat_sec
    beat_int = np.floor(rel_beats)
    frac = rel_beats - beat_int

    if shuffle:
        if allow_32nd:
            candidates = np.array([0.0, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 5.0 / 6.0, 1.0])
        else:
            candidates = np.array([0.0, 1.0 / 3.0, 0.5, 5.0 / 6.0, 1.0])
    else:
        if allow_32nd:
            candidates = np.linspace(0.0, 1.0, 9)
        else:
            candidates = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    best_frac = float(candidates[int(np.argmin(np.abs(candidates - frac)))])
    snapped = bar1_sec + (beat_int + best_frac) * beat_sec
    return float(t_sec + strength * (snapped - t_sec))
```

---

## 2. 65536点FFTクロマによる調性・転調解析と理論ボイシング

### 低域FFTの分解能要件
`44100 Hz` において `nfft = 4096` ではビン間隔が `10.77 Hz` となり、`A1 (55.0 Hz)` と `Bb1 (58.27 Hz)` を分離できず半音下のキーへ誤判定する。必ず **`nfft = 65536`（`0.67 Hz/bin`）** 以上へゼロパディングしてクロマを集計する。また、Aメロとサビで転調（例：`Bbm` → `Ebm`）する曲が多いため、曲全体の一括平均ではなく **4〜8小節（またはセクション）単位** でクロマを確認する。

### 音楽理論コードボイシング展開
`Other.wav` のFFT上位ピークをそのまま和音として鳴らすと倍音や打楽器成分により半音ぶつかりが生じる。必ずコードシンボルへ還元してから `F3..A4`（MIDI `53..71`）域へスムーズにボイシングする。

```python
PITCH_MAP: dict[str, int] = {
    "C": 0, "Db": 1, "C#": 1, "D": 2, "Eb": 3, "D#": 3,
    "E": 4, "F": 5, "Gb": 6, "F#": 6, "G": 7, "Ab": 8, "G#": 8,
    "A": 9, "Bb": 10, "A#": 10, "B": 11, "Cb": 11,
}

CHORD_SHAPES: dict[str, list[int]] = {
    "m9":    [0, 3, 7, 10, 14],
    "m7":    [0, 3, 7, 10],
    "m7b5":  [0, 3, 6, 10],
    "maj7":  [0, 4, 7, 11, 14],
    "9":     [0, 4, 7, 10, 14],
    "7":     [0, 4, 7, 10],
    "7#9":   [0, 4, 10, 15],
    "7b9":   [0, 4, 10, 13],
    "7sus4": [0, 5, 7, 10, 14],
    "dim7":  [0, 3, 6, 9],
}

def parse_chord(symbol: str) -> tuple[int, tuple[int, ...], set[int]]:
    """Return (bass_root_midi, close_voicing_F3_to_B4, valid_pitch_classes)."""
    core, bass_name = symbol.split("/", 1) if "/" in symbol else (symbol, None)
    root_name, qual = (core[:2], core[2:]) if len(core) >= 2 and core[1] in ("b", "#") else (core[:1], core[1:])

    root_pc = PITCH_MAP[root_name]
    bass_pc = PITCH_MAP[bass_name] if bass_name else root_pc
    bass_midi = 36 + bass_pc
    if bass_midi > 43:
        bass_midi -= 12

    voicing: list[int] = []
    pcs: set[int] = {bass_pc}
    for iv in CHORD_SHAPES[qual]:
        pcs.add((root_pc + iv) % 12)
        m = 48 + root_pc + iv
        while m < 54:
            m += 12
        while m > 72:
            m -= 12
        voicing.append(m)
    return bass_midi, tuple(sorted(set(voicing))), pcs
```

---

## 3. セクション別ドラム解析（ローファイイントロ漏れ対策含む）

`Drums.wav`（または2ミックスの打楽器帯域）から各セクションのビート型を特定する際は、以下の4帯域に分けて各スロット（8分または16分シャッフル）のRMSを計測する：
- **Kick sub**: `35–115 Hz`
- **Snare fundamental (胴鳴り)**: `175–360 Hz`（オープンハイハットとの誤認防止に使う）
- **Snare wire / Clap / Rim**: `1400–4500 Hz`（`175–360 Hz` が同時に高ければフルスネア、`175–360 Hz` が低ければリムショット/クラップまたはオープンハットのシズル成分）
- **Hi-hat**: `6500–14500 Hz`

**重要な設計原則**:
1. **局所基準での閾値判定**: ラジオ風フィルターのかかったイントロやアウトロは、サビより `-12〜-15 dB` 小さく `115 Hz` 以下もカットされている。曲全体の最大値基準ではなく、**その4小節区間の90パーセンタイル値** と中域（`200–1200 Hz`）エネルギーを見てローファイビートを拾う。
2. **ハイブリッド構成**: サビやドロップなどの4つ打ち・ハーフタイム・倍テン裏打ちといった骨格ビートは確定パターンで揺らぎなく組んだ上で、小節末のフィルイン・タム回し・ストップ＆ゴーのキメ（例：ラスサビ頭4小節のブレイク連打）を波形計測と1:1で一致させる。

---

## 4. 5msベクトル化YIN（CMNDF）とベース採譜（キックサブ被り除去）

### 高速ベクトル化YIN（`hop = 220` ≒ 5ms）
ループを使わずFFT相互相関と累積二乗和でCMNDF（累積平均正規化差分関数）を一括計算し、放物線補間でサブサンプル精度のF0と非周期性（`aperiodicity`）を得る。

```python
def yin_pitch_contour(
    wav_mono: np.ndarray,
    sr: int = 44100,
    fmin: float = 38.2,
    fmax: float = 950.0,
    hop: int = 220,
    win: int = 2048,
    gate_db: float = -32.0,
    yin_thresh: float = 0.17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 5ms-hop YIN (CMNDF) returning (f0_hz, gated_rms_env, aperiodicity)."""
    half_w = win // 2
    padded = np.pad(wav_mono, (half_w, half_w + win), mode="constant")
    n_frames = (len(wav_mono) + hop - 1) // hop

    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = padded[idx]
    x1 = frames[:, :half_w]

    rms = np.sqrt(np.mean(x1 ** 2, axis=1) + 1e-18)
    gate_lin = float(np.percentile(rms, 98) + 1e-12) * (10.0 ** (gate_db / 20.0))
    env = np.where(rms > gate_lin, rms, 0.0)

    lag_min = max(2, int(sr / fmax))
    lag_max = min(half_w - 2, int(sr / fmin))

    nfft = 1 << int(np.ceil(np.log2(win + half_w)))
    cc = np.fft.irfft(
        np.fft.rfft(frames, n=nfft, axis=1) * np.conj(np.fft.rfft(x1, n=nfft, axis=1)),
        n=nfft,
        axis=1,
    )[:, :half_w]

    csum = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    diff = np.maximum(0.0, csum[:, half_w : half_w + 1] + (csum[:, half_w : 2 * half_w] - csum[:, :half_w]) - 2.0 * cc)

    taus = np.arange(1, half_w, dtype=np.float64)[None, :]
    cmndf = np.ones((n_frames, half_w), dtype=np.float64)
    cmndf[:, 1:] = (diff[:, 1:] * taus) / np.maximum(np.cumsum(diff[:, 1:], axis=1), 1e-12)

    sub = cmndf[:, lag_min : lag_max + 1]
    is_min = np.zeros_like(sub, dtype=bool)
    is_min[:, 1:-1] = (sub[:, 1:-1] <= sub[:, :-2]) & (sub[:, 1:-1] < sub[:, 2:])
    under = is_min & (sub < yin_thresh)

    best_rel = np.where(np.any(under, axis=1), np.argmax(under, axis=1), np.argmin(sub, axis=1))
    best_lag = best_rel + lag_min
    rows = np.arange(n_frames)
    aperiodicity = cmndf[rows, best_lag]

    y0 = cmndf[rows, np.maximum(1, best_lag - 1)]
    y1 = aperiodicity
    y2 = cmndf[rows, np.minimum(half_w - 1, best_lag + 1)]
    denom = y0 - 2.0 * y1 + y2
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / denom, 0.0)
    f0 = np.clip(sr / np.maximum(best_lag.astype(np.float64) + np.clip(shift, -0.5, 0.5), 1.0), fmin, fmax)
    return f0, env, aperiodicity
```

### Demucs分離ベースステムの「キックサブロー被り」対策
Demucs等の音源分離モデルでは、4つ打ちキックの超低域（`32–45 Hz`）が `Bass.wav` に漏れ込む。そのまま `fmin=35 Hz` でYINを走らせると、たとえば `Cbmaj7` コードの裏でキック由来の `D1 (36.7 Hz, MIDI 26)` が検出され、深刻な不協和音とローエンド過多を引き起こす。

1. **物理最低弦でのHPF**:
   - 標準4弦ベースなら `E1 (41.2 Hz, MIDI 28)` → `40.0 Hz` HPF、`fmin = 40.5 Hz`
   - 半音下げ（Ebチューニング）や5弦ドロップなら `Eb1 (38.89 Hz, MIDI 27)` → `37.5 Hz` HPF、`fmin = 38.2 Hz`
2. **サブオクターブ域（`MIDI <= 30`）のコードトーン検証**:
   - `m_val <= 30`（`Eb1..Gb1`）が検出された場合、そのピッチクラス `m_val % 12` が現在時刻のコード構成音に含まれていなければ、キック被りまたはサブハーモニック誤検出とみなして `m_val += 12`（1オクターブ上）へ折り返す。
3. **スラップ奏法 vs 指弾きの自動判別**:
   - `600–2600 Hz` バンドのノート頭40msピーク強度が高ければ `slap=True`、Bメロ等のウォーキングベース区間では `slap=False` に切り替える。

---

## 5. ボーカル採譜・SVP/MIDI連携と日本語促音（`cl`）・長音（`-`）処理

### A. 音声ステムのみからボーカルを採譜する場合
- **連続F0の直接発振は厳禁**: 10msごとのF0曲線を補間してオシレータを鳴らすとテルミンのような不安定な揺れになる。
- **ビブラート耐性ヒステリシス（`0.72 semitone`）**: 人間のビブラート振幅（`±0.35〜0.5` 半音）でロングトーンが細切れにならないよう、現在保持中の中心ノートから `0.72` 半音以上離れた状態が `25 ms`（5フレーム）以上続いたとき、またはRMS包絡が前フレーム比 `1.65` 倍以上に再アタックしたときのみノートを分割する。
- **ハモリ重唱区間の保護**: サビ後半のフック等で複数人のコーラスが重なると `aperiodicity` が上昇し単音YINが跳躍する。`aperiodicity < 0.35` で有声判定し、直前・直後ノートから `±11` 半音以上孤立して跳んだ短音（`< 0.16s`）はオクターブ補正（`±12`）する。

### B. Synthesizer V（`.svp`）を読み込む場合
`.svp` はJSON構造であり、`mainGroup` 直下のノートと `library` UUID参照の `groups` の両方を読む必要がある。さらに日本語歌詞特有の制御トークンを適切に処理する。

```python
import json
from pathlib import Path

BLICKS_PER_BEAT = 705_600_000

def parse_svp_clean_events(svp_path: Path, beat_offset: float = 0.0) -> list[tuple[float, float, int, str, bool]]:
    """Parse .svp into (beat_from_bar1, dur_beats, midi_pitch, track_name, is_legato)."""
    raw = svp_path.read_text(encoding="utf-8-sig").rstrip("\x00")
    data = json.loads(raw)
    lib_map = {g["uuid"]: g for g in data.get("library", []) if "uuid" in g}
    all_events: list[tuple[float, float, int, str, bool]] = []

    for tr in data.get("tracks", []):
        tname = tr.get("name", "track")
        raw_notes: list[tuple[float, float, int, str]] = []
        for n in tr.get("mainGroup", {}).get("notes", []):
            raw_notes.append((n["onset"] / BLICKS_PER_BEAT, n["duration"] / BLICKS_PER_BEAT, int(n["pitch"]), n.get("lyrics", "")))
        for ref in tr.get("groups", []):
            grp = lib_map.get(ref.get("groupID"))
            if not grp:
                continue
            bo, po = ref.get("blickOffset", 0), int(ref.get("pitchOffset", 0))
            for n in grp.get("notes", []):
                raw_notes.append(((n["onset"] + bo) / BLICKS_PER_BEAT, n["duration"] / BLICKS_PER_BEAT, int(n["pitch"]) + po, n.get("lyrics", "")))
        raw_notes.sort(key=lambda x: x[0])

        cleaned: list[list] = []
        for onset_b, dur_b, pitch, lyr_raw in raw_notes:
            lyr = lyr_raw.strip().lower()
            ob = round(onset_b + beat_offset, 4)
            db = round(dur_b, 4)
            if lyr in ("br", "sil", "pau", "r"):
                continue  # ブレス・休符は無音
            if lyr == "cl":
                # 日本語の促音「っ」：発音せず、直前ノートをわずかに短く切って歯切れを作る
                if cleaned and abs((cleaned[-1][0] + cleaned[-1][1]) - ob) < 0.03:
                    cleaned[-1][1] = round(max(0.08, cleaned[-1][1] - 0.04), 4)
                continue
            if lyr == "-" and cleaned and abs((cleaned[-1][0] + cleaned[-1][1]) - ob) < 0.03:
                if cleaned[-1][2] == pitch:
                    cleaned[-1][1] = round(cleaned[-1][1] + db, 4)  # 同音タイ結合
                    continue
                cleaned.append([ob, db, pitch, tname, True])  # 異音メリスマ（レガート）
                continue
            cleaned.append([ob, db, pitch, tname, False])

        for item in cleaned:
            all_events.append((item[0], item[1], item[2], item[3], item[4]))
    return all_events
```

### C. SVP/MIDI と実音声ステム（`Vocals.wav`）の時刻・音高アライメント検証
SVPやMIDIには冒頭にカウント用の空白小節（例：2小節＝8拍）が入っていることが多い。
1. SVPの全ノート区間を1、無音区間を0とした5msステップのバイナリ包絡を作り、`Vocals.wav` の5ms RMS包絡との正規化相互相関（コサイン類似度）が最大になるオフセット秒 `t0` を求める（一致していれば相関 `> 0.85` になる）。
2. `aperiodicity < 0.10` のクリーンなロングトーン数十個について `median(Real_YIN_MIDI - SVP_MIDI)` を計算し、キー移調やオクターブ差（`0.00 st` か `±12.00 st` か）を必ず確認してから統合する。


---

## 6. ニューラル多音採譜（YourMT3+）・ステム再分離・和声検閲の実戦知見

### A. `Other` ステム再分離の限界
- すでに `Drums` / `Bass` / `Vocals` を除いた `Other_Inst` を `htdemucs_6s` 等で 6 ステム再分離しても、`Drums`・`Bass`・`Vocals` の 3 本は無音になるだけで、ブラス・ストリングス・シンセは依然 `Other` に混在したまま残る。
- 存在しない、または特定セクションで休止しているパート（例：Aメロの `Piano`）は、分離ノイズ（`-35 dBFS` 程度の水中状残響）しか残らない。

### B. `YourMT3+` への入力設計（単体ステム入力による無調幻覚の防止）
- `NeuralNote` / `basic-pitch` は単一楽器向け軽量 CNN のため、Suno 音源や複数楽器混在ステムの多音採譜には向かない。多楽器同時採譜には `YourMT3+` (`YPTF.MoE+Multi`) を用いる。
- Blackwell 世代 GPU（RTX 5060 Ti / `sm_120` 等）では PyTorch `cu128` 以降と Python 3.12 仮想環境（`.venv-mt3` 等）を DAW/VST 用環境とは分離して構築する。
- **重要：`YourMT3+` に無音や分離ノイズを含む単体ステムを個別入力（特に FP16）してはならない。** 高域倍音クラスター（`C7..Db8` 付近）の無調幻覚が発生し、後段のゲイン正規化で爆音化する原因になる。
- `YourMT3+` へは **`Perc + Bass + Other_Inst` をメモリ上で加算した 1 本のインストミックス（またはフルミックス）を FP32 (`-pr 32`)** で渡し、UVR 等の追加分離ステムは採譜入力ではなく **各時刻の局所 RMS エネルギーによる楽器ルーティング補助＆無音ゲート審判** に用いる。

### C. 動的ベロシティ復元と多層和声検閲
- MT3 系モデルは固定ベロシティ出力のため、対応ソース波形のオンセット前後（`-5ms..+40ms`）のバンドパス RMS から動的ベロシティを復元する。
- 短 2 度（`1 st`）・短 9 度（`13 st`）衝突チェックだけでは調性外の音が素通りするため、以下の多層ガードを順に適用する：
  1. **実波形無音ゲート**: `e_other_total < 0.07`、`e_bass < 0.08`、`e_perc < 0.06` 等の無音区間の誤検出ノートを除外する。
  2. **キースケール＋アクティブコード構成音へのスナップ／除外**: 現在のキースケールまたはアクティブな半小節コード構成音から外れた音を `±1` 半音でコードトーンへスナップ（または除外）する。
  3. **同時発音数上限と低音域インターバル下限**: 楽器ごとの同時発音数を最大 4 声に制限し、`E3 (MIDI 52)` 未満での狭い和音（`< 4 st`、`< C3` で `< 7 st`）を除去する。
  4. **ベースのモノフォニック化**: 同時重複したベース音を排除し、前のノートの末尾を次のオンセットで切って和音化を防ぐ。
  5. **ドラムのゴーストノート抑制とキット制限**: 非バックビート連続スネアをゴーストノート帯（MIDI `24..46`）へ落とし、未対応ラテンパーカッション誤検出を除外する。

### D. アクティブ RMS 正規化の上限ガードと VST3 連携
- スパースなステムの過大増幅を防ぐため、`_gain_match_active_rms` には最大ゲイン上限（例：`max_gain = 4.0` / `+12 dB`）を設ける。
- `Kontakt 8` 等の VST3 音源では事前プローブでオクターブズレ・ポリフォニー・ロングテールを自動計測し、クリーン系ファンクギターではアンプ歪みの `wet` を抑える（`0.20` 前後）。

---

## 7. `tsumugi`（`anime-song/tsumugi`）によるステム別採譜と VST3 ハイブリッド運用

### A. `YourMT3+` との使い分け
- **`YourMT3+`**: ミックス全体の一貫性・ドラム／コード構造の把握に向くが、分離ノイズを含む単体ステムを入力すると高域クラスターのハルシネーションが起きやすい。
- **`tsumugi`**: `Transkun` を拡張した Neural Semi-CRF モデルで、**分離済みの単体ステムに直接 `--type` 別専用モデルを当てても高域ハルシネーションが起きにくい**。特に `bass_v2` による 16 分ベースグルーヴや、`guitar_v1_5` による高速オブリガート・カッティング、`vocal` のピッチ精度に優れる。

### B. 環境構築と基本推論コマンド
- `pyproject.toml` に CUDA 13.0 (`pytorch-cu130`) と `triton-windows` が定義されているため、Blackwell 世代 GPU（RTX 5060 Ti 等）でも専用環境として `uv sync --locked --extra stem` で構築できる（FluidSynth による実音比較後処理を使う場合は公式バイナリ等を併用）。
- ステムごとにモデルを切り替えて推論する（初回実行時に Hugging Face からチェックポイントを自動取得）：

```powershell
.\.venv\Scripts\python.exe -m instrument_agnostic_amt.amt.cli.infer `
  --audio <stem.wav> --output-midi <out.mid> --type <model_type> --device cuda
```

| 入力ステム | 推奨 `--type` | 特徴・実戦上の注意 |
| :--- | :--- | :--- |
| `Bass.wav` | `bass_v2` | ベース帯域（`F1..Eb3` 付近）に収まり、16 分ゴーストやオクターブ跳躍の再現性が高い。スラップ／シンセの分類は `electric bass` に寄るため VST3 側で音色固定する。 |
| UVR 分離 Guitar | `guitar_v1_5` | クリーン〜クランチのカッティングや高速オブリガートに強い。歪みの強いギターやステム内の他楽器ブリードは和声検閲側で整理する。 |
| `Other_Inst.wav` | `other_v1_5` | キー・ブラス・ストリングスを拾えるが、一部ノートに楽器誤分類（例：`Sitar` / `Accordion` 等）が混ざる。`guitar_v1_5` を併用する場合はギター帯域プログラム（`24..31`）を除外して重複を防ぐ。 |
| `Perc.wav` | `drums_v1_5` | キット音色が約 22 種にまとまりやすいが、位置づけとしては実験的（Experimental）モデルのため、`ALLOWED_KIT_PITCHES` フィルタを併用する。 |
| `Vocals1.wav` | `vocal` | 主旋律の音域・インキー率が高い。ハモリ付きボーカルの場合は `vocal_harmony_v1_5` も選択可。 |

### C. VST3 パイプラインへの統合手順
1. **MIDI → JSON 変換**: `tsumugi` 側 `.venv` の `pretty_midi` で各 `.mid` の `onset`, `offset`, `pitch`, `vel`, `program`, `is_drum` を 1 つの JSON（例：`tsumugi_notes.json`）へ書き出す。
2. **和声検閲とパート振り分け**: DAW/VST 用 `.venv` 側で JSON を読み込み、セクション 6-C の検閲（無音区間除外・`ALLOWED_KIT_PITCHES`・キースケール＋アクティブコード制約・4 声ポリフォニー上限・低音域インターバル整理・ベースモノフォニック化）を通して `render_vst_song(..., arr_override=...)` へ渡す。
3. **メリット**: `score.py` からのコード補完なしでも採譜ノート主体で中高域（250 Hz〜16 kHz）の情報量とグルーヴを確保でき、VST3 音源のリアルなダイナミクスと両立できる。
