# python-music-producer

軽量な Python（`numpy` / `scipy`）のデジタル信号処理（DSP）を中心に、楽曲解析・音源合成・編曲・ヒューマナイズ・スコア監査・ミキシング・マスタリング・品質検証を行うためのエージェントスキル。

- 標準構成は **Pure Python（`numpy` / `scipy`）のみ** で動作します（Surge XT・FluidSynth・大型サンプルバンクは同梱・導入しません）。
- 環境にローカルの **VST3 音源・エフェクト** がインストールされている場合のみ、オプションとして `references/vst3-optional.md` のパターンで併用できます。
- CC0 サウンドバンクや Surge XT（Airwindows FX）を使ったゼロからのオリジナル器楽曲・ゲームループ制作は、別スキル `music-production`（`owoevan-dev/music-skill`）との併用を想定しています。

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
│   ├── composition-and-performance.md   # 単調/硬直診断・エネルギー設計・軽量Pure Pythonヒューマナイズ
│   ├── dsp-synth-recipes.md             # PolyBLEPオシレータ・各楽器DSP合成レシピ
│   ├── mixing-and-mastering.md          # 位相修復・ノイズ除去・減算EQ・BS.1770-4マスタリング・検証
│   └── vst3-optional.md                 # オプション：ローカルVST3音源・エフェクト最小ブリッジ
└── scripts/
    ├── inspect_audio.py                 # BPM・シャッフル・オフセット・キー推定CLI
    ├── review_score.py                  # 標準ライブラリのみのレンダリング前スコア監査CLI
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

## 関連プロジェクト・併用によるクオリティ向上

本スキルは Pure Python（`numpy` / `scipy`）単体で軽量に動作する前提ですが、以下のツール・スキルを併用することで音色や表現のクオリティを引き上げられる可能性があります。

- **[DawDreamer](https://github.com/DBraun/DawDreamer)**（`https://github.com/DBraun/DawDreamer`）
  - Python からローカルの VST3 音源・エフェクト・FAUST DSP をオフライン処理できる DAW エンジンです。環境に手持ちの VST3（生楽器系ライブラリやリバーブ・サチュレータ等）がある場合、`references/vst3-optional.md` の手順で該当パートやバスへ組み込めます。
- **[music-skill (`music-production`)](https://github.com/owoevan-dev/music-skill)**（`https://github.com/owoevan-dev/music-skill`）
  - CC0 サウンドバンク（SF2/SF3/SFZ）と Surge XT（Airwindows FX を含む）を用いて、オリジナル器楽曲・ゲームループをノート単位で作編曲・レンダリングする別スキルです。`music-skill` で書き出したインストステムに RVC / Synthesizer V ボーカルを合わせ、本スキルで MIX・マスタリングする連携もできます。

## 注意

- 既存曲の再現・アレンジでは、参照音源の生波形をそのまま出力に混ぜず、解析・採譜用途に限定して DSP 合成する方針を基本としています。
- 本スキルは 64-bit float 内部処理と 24-bit PCM WAV 出力、数値検証＋実聴チェックの 2 段階ゲートを前提に設計しています。
