# python-music-producer

Python（`numpy` / `scipy`）のデジタル信号処理（DSP）で、楽曲解析・音源合成・編曲・ミキシング・マスタリング・品質検証を行うためのエージェントスキル。

## 主な対応入力・ワークフロー

- **2ミックス音源**: BPM・拍位相・シャッフル比率・セクション別クロマ解析（65536点 FFT）、必要に応じたステム分離からの再構築
- **分離ステム（Suno / UVR / Demucs）＋差し替えボーカル（RVC 等）**: タイムアラインメント確認、末尾ポップノイズ除去、交差相関に基づく安全な位相修復（M/S 幅制御 / 極性反転）、ドラム高域ノイズ 3 段レストア、ベース倍音補完、減算 EQ・動的 M/S ボーカルポケット・BS.1770-4 Gated LUFS マスタリング
- **SVP / MIDI / UST / コード譜**: Synthesizer V（`.svp`）のグループ展開と日本語記号（促音・長音・ブレス）処理、音源ステムとの包絡相互相関アラインメント
- **オリジナル作曲**: セクション構成（抜き差し・無音ブレイク）と PolyBLEP 帯域制限シンセによる作曲・レンダリング

## ファイル構成

```text
python-music-producer/
├── SKILL.md                             # スキル本体（入力分岐・6フェーズのワークフロー）
├── README.md                            # 本ドキュメント
├── .gitignore
├── references/
│   ├── analysis-and-transcription.md    # オフセット特定・シャッフル判定・FFTクロマ・YIN・SVP/MIDI解析
│   ├── dsp-synth-recipes.md             # PolyBLEPオシレータ・各楽器DSP合成レシピ
│   └── mixing-and-mastering.md          # 位相修復・ノイズ除去・減算EQ・BS.1770-4マスタリング・検証
└── scripts/
    ├── inspect_audio.py                 # BPM・シャッフル・オフセット・キー推定CLI
    └── verify_master.py                 # 書き出しWAVの自動音響メトリクス検証CLI
```

## 導入方法

このリポジトリの内容を、利用するエージェントのスキルディレクトリへ配置します。

- **Antigravity / VS Code（GitHub Copilot 等）**: ワークスペースの `.agents/skills/python-music-producer/`
- **Claude Code 等**: それぞれのスキル参照ディレクトリへ `python-music-producer/` ごとコピー

```powershell
git clone https://github.com/mana2p/python-music-producer.git .agents/skills/python-music-producer
```

## 必要環境

- Python 3.10 以降（仮想環境 `.venv` での運用を推奨）
- `numpy` / `scipy`
- `ffmpeg`（MP3 書き出し・試聴用変換）

## 注意

- 既存曲の再現・アレンジでは、参照音源の生波形をそのまま出力に混ぜず、解析・採譜用途に限定して DSP 合成する方針を基本としています。
- 本スキルは 64-bit float 内部処理と 24-bit PCM WAV 出力、数値検証＋実聴チェックの 2 段階ゲートを前提に設計しています。
