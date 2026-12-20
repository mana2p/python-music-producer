# 作編曲・演奏ヒューマナイズ指針（Pure Python 親和エッセンス）

`owoevan-dev/music-skill` の設計知見のうち、軽量 Pure Python DSP 環境にそのまま取り込める「フレーズ設計・エネルギー展開・演奏表現」の原則と軽量実装レシピをまとめたリファレンス。
※CC0 サウンドバンクや Surge XT（Airwindows FX）を使ったオリジナル器楽曲制作は別スキル `music-production` に任せ、本スキルでは軽量な Pure Python ワークフロー内で使う。

## 目次
1. [「単調（Dull）・硬直（Stiff）」の3層切り分け診断](#1-単調dull硬直stiffの3層切り分け診断)
2. [エネルギー曲線とクライマックス設計](#2-エネルギー曲線とクライマックス設計)
3. [変化の5次元マトリクス](#3-変化の5次元マトリクス)
4. [軽量 Pure Python ヒューマナイズ実装レシピ](#4-軽量-pure-python-ヒューマナイズ実装レシピ)

---

## 1. 「単調（Dull）・硬直（Stiff）」の3層切り分け診断

打ち込み曲が「音程やタイミングは合っているのに味気ない」と感じるときは、闇雲にランダム揺らぎを足すのではなく、以下の3層を順に切り分ける。

1. **フレーズ層（Melody / Arc）**
   - 各フレーズが「向かう目標音」と「終わり方の変化（弱い終止 → 強い終止）」を持っているか。
   - 歌や管楽器のように「息継ぎ（休符）」があるか。休符なしに詰め込むと棒読みに聴こえる。
2. **接続層（Connection / Articulation）**
   - ノートの論理終端・離鍵・次音の立ち上がり・余韻テイルを分けて考える。
   - スタッカートの短ゲート、メロディのレガート接続、コード変化に連動したピアノペダル（CC64 相当のリリース延長）を使い分ける。
3. **伴奏層（Role / Voicing）**
   - 伴奏が主旋律と同じリズムをなぞったり、コード楽器が100%全音同時打鍵・同時離鍵（ブロック和音）になったりすると硬直して聴こえる。
   - 低音・和音・リズム・対旋律・フィルの役割を分け、各パートが異なるリズム位置と音域を受け持つ。

**重要な原則**：研究（Senn et al. 2016 等）では、過度なマイクロタイミング揺らぎ（ジッター）はむしろグルーヴ評価を下げる。単調さ・硬直の主原因は「同じループの長時間反復」「セクション間の密度・音域差の不足」「全音同時打ちブロックコード」にあり、まずは**譜面側のリズム・ボイシング・展開**を直す。

---

## 2. エネルギー曲線とクライマックス設計

打ち込み始める前に、セクションごとの **音数密度（notes/bar）・参加パート・音域・ダイナミクス** を設計し、「積み上げる場所／呼吸する場所／頂点」を決める。

1. **頂点（High Point）の位置を先に決める**:
   - 楽器を少しずつ足して上昇させると滑らかに高まり、ブレイクから一斉投入すると段差のあるインパクトになる。
2. **要素を温存する（Hold Back）**:
   - メロディ最高音のロングトーン、最大編成、最広音域、最大音量を序盤に出し切らず、クライマックスまで取っておく。
3. **到達時に 3〜4 個の仕掛けを重ねる**:
   - 新しいパートの参入（ブラス、ストリングス、コーラスパッド、リード対旋律など）
   - 音域の拡大（メロディ上昇＋ベース1オクターブ降下の同時展開）
   - 意外性のある和声（偽終止、`♭VI` / `♭VII` 借用、半音転調など）
   - 頂点での倚音（アッポジャトゥーラ：コード外音から順次進行で解決）
   - ソロとトゥッティの掛け合い
   - ブレイク・抜き差し（サビ直前 1〜3 拍の無音化、キックとベースの一時抜き）

---

## 3. 変化の5次元マトリクス

ループや反復セクション（特に 8 小節以上の繰り返し）が単調になったら、モチーフの個性を保ちつつ **一度に 1〜2 次元** だけ変化させる。

| 次元 | 具体的な変化パターン |
| :--- | :--- |
| **Texture（編成）** | レイヤーの抜き差し、キック＋ベースを 1 小節抜いて戻す、ブレイクダウン |
| **Register（音域）** | 伴奏を 1 オクターブ上げる、サビでオープンボイシングへ広げる、到着点でベースを下げる |
| **Rhythm（リズム）** | ハイハットを 8 分→ 16 分へ、ハーフタイム⇔倍テン切替、サビ前シンコペーションのプッシュ |
| **Harmony（和声）** | 再現部でのリハモ、動くコードの下のペダルポイント、ターンアラウンドでの借用和音 |
| **Melody（旋律）** | 音価・リズム変更、音程の拡張/縮小、反復進行（シークエンス）、断片化 |

---

## 4. 軽量 Pure Python ヒューマナイズ実装レシピ

標準ライブラリ＋`numpy` だけで使える演奏表現ユーティリティ。スイングや拍位置（グルーヴの骨格）とは切り離し、**小さな自然な揺らぎ**だけを付与する。

- **フレーズアーチ（KTH ルール風）**: フレーズ前半から頂点に向けて緩やかに強め、終端で力を抜く（`±10〜16%` 程度）。
- **和音トップ音の先行＆微強調（Goebl 2001）**: ピアノやギターのコードでは、最も高い音（メロディ音）をわずかに強く・早く鳴らし、内声を抑える。
- **スタッガードコード**: 全音を同サンプルで発音させず、音程順に `3〜12 ms` 程度ずらして打鍵する。
- **奏者タイミング揺らぎ**: 標準偏差 `2〜8 ms` 程度に留める（誇張するとズレた演奏に聴こえる）。
- **遅発音パートのプリディレイ補正**: アタックが遅いストリングスやパッドは、ノートごとの揺らぎではなくパート単位で `offset_ms = -60〜-90 ms` 前倒しして拍頭感を合わせる。
- **ピアノペダルの踏み替え**: コード変化時にペダルを切り（直前ノート群のリリースを短く整理）、同じ和音内のみ余韻を繋ぐ。曲末ではペダルを確実に離す。

```python
from __future__ import annotations

import numpy as np


def phrase_arch_velocity(
    pos_in_phrase_01: float,
    base_vel: float,
    arch_depth: float = 0.14,
    peak_pos: float = 0.62,
) -> float:
    """Apply KTH-style phrase arch to normalized note velocity (0.05..1.0)."""
    x = float(np.clip(pos_in_phrase_01, 0.0, 1.0))
    if x <= peak_pos:
        shape = np.sin(0.5 * np.pi * x / max(1e-6, peak_pos))
    else:
        shape = np.cos(0.5 * np.pi * (x - peak_pos) / max(1e-6, 1.0 - peak_pos))
    return float(np.clip(base_vel * (1.0 + arch_depth * (shape - 0.5)), 0.05, 1.0))


def humanize_chord_voicing(
    midi_notes: list[int],
    onset_sec: float,
    base_vel: float,
    strum_ms: float = 7.0,
    top_lead_ms: float = 4.0,
    top_vel_boost: float = 0.08,
    rng: np.random.Generator | None = None,
    jitter_ms_std: float = 3.0,
) -> list[tuple[int, float, float]]:
    """Return list of (midi, onset_sec, vel) with staggered timing and top-voice emphasis."""
    ordered = sorted(midi_notes)
    n = len(ordered)
    if n == 0:
        return []
    gen = rng if rng is not None else np.random.default_rng(42)
    out: list[tuple[int, float, float]] = []
    for i, m in enumerate(ordered):
        is_top = (i == n - 1) and (n > 1)
        spread_ms = (i - 0.5 * (n - 1)) * (strum_ms / max(1, n - 1)) if n > 1 else 0.0
        lead_ms = -top_lead_ms if is_top else 0.0
        jit_ms = float(np.clip(gen.normal(0.0, jitter_ms_std), -8.0, 8.0))
        t_i = max(0.0, onset_sec + (spread_ms + lead_ms + jit_ms) / 1000.0)
        v_i = base_vel + (top_vel_boost if is_top else -0.02 * (n - 1 - i))
        out.append((m, t_i, float(np.clip(v_i, 0.05, 1.0))))
    return out


def apply_part_offset_sec(onset_sec: float, offset_ms: float) -> float:
    """Shift slow-speaking instrument parts earlier (e.g., strings offset_ms=-80.0)."""
    return max(0.0, onset_sec + offset_ms / 1000.0)


def apply_pedal_release_at_chords(
    notes: list[dict],
    chord_change_beats: list[float],
    release_gap_beat: float = 0.03,
) -> list[dict]:
    """Clamp sustaining piano notes slightly before each chord change to emulate damper pedal lift."""
    changes = sorted(chord_change_beats)
    out: list[dict] = []
    for note in notes:
        n_copy = dict(note)
        t0 = float(n_copy["onset_beat"])
        t1 = t0 + float(n_copy["dur_beat"])
        for chg in changes:
            if t0 < chg < t1:
                n_copy["dur_beat"] = max(0.05, chg - release_gap_beat - t0)
                break
        out.append(n_copy)
    return out
```
