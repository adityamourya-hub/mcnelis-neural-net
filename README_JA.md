# McNelis Neural Net

[English](README.md) · [简体中文](README_ZH.md) · 日本語

McNelis Neural Net は、米ドル建ての金現物（XAU/USD）を研究するツールです。15 分足を読み込み、各モデルの学習に使っていない期間でニューラルネットワークの予測とリッジ回帰の基準値を比較します。レポートでは、予測が改善した期間、仮想ポジションにかかったコスト、データの鮮度や根拠が不足しているために最新予測が保留された理由を確認できます。

モデルは Paul D. McNelis の *Neural Networks in Finance* を参考にしています。板や約定の仕組みを調べるために、気配値の記録、スプレッド分析、独立したマッチングシミュレーターも用意しています。OANDA 連携は価格の読み取り専用です。例には合成データを使用しており、実際の金市場での予測上の優位性は未検証です。

[クイックスタート](#クイックスタート) · [手元のデータを使う](#手元のデータを使う) · [気配値の取得とリプレイ](#気配値の取得とリプレイ) · [ドキュメント](#ドキュメント)

## クイックスタート

Python 3.11–3.14 を使い、クローンまたは展開したプロジェクトのルートで実行します。Windows では PowerShell で `.venv\Scripts\Activate.ps1` を実行して仮想環境を有効にします。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
xaubot demo
```

ブラウザーで `outputs/demo/report.html` を開きます。まず **Model evidence** でモデルとベースラインの結果を見比べ、次に **Simulation & costs** でスプレッドやスリッページを引き上げたときの変化を確認します。再分析に使える CSV と JSON も同時に出力されます。

[生成済みレポート](examples/demo/report.html)をダウンロードしたり、[GitHub Releases](https://github.com/adityamourya-hub/mcnelis-neural-net/releases) から wheel を入手したりできます。インストール後のデモはオフラインで動作します。Docker の手順は[日本語の利用ガイド](docs/USAGE_JA.md)にあります。

## 手元のデータを使う

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

確定済みの XAU/USD 現物のローソク足を使用します。必須列は `timestamp,open,high,low,close` です。時刻にはタイムゾーンを含め、各足の**開始時刻**を指定してください。売り気配と買い気配があれば一緒に渡します。レポートで観測された気配値とモデルで仮定したスプレッドのどちらを使ったか確認できます。

既定設定では学習に使えるデータが 3,000 件以上必要です。特徴量計算用の準備区間とテスト区間も確保してください。[日本語の利用ガイド](docs/USAGE_JA.md)では、CSV 仕様、OANDA からの取得、マクロ経済指標の公表時点、経済イベント、監視コマンドを説明しています。

| 出力ファイル | 内容 |
| --- | --- |
| `report.html` | 学習に使っていない期間のスコア、コスト条件、仮想取引台帳 |
| `metrics.json` | 検証区間の境界、診断、仮定、入力ハッシュ |
| `latest_research.json` | 最新の予測区間、状態、保留の理由 |
| `predictions.csv` | 学習外の期間の予測値と実測された目的変数 |
| `simulation_ledger.csv` | 仮想約定、コスト、見送り理由 |
| `config_used.json` | 実行時に使用した設定 |

## 気配値の取得とリプレイ

プロジェクトのルートから付属のサンプルを実行します。口座や認証情報は不要です。

```bash
xau-capture-quotes --fixture examples/microstructure/oanda_fixture.jsonl --out outputs/fixture_quotes.csv --events outputs/fixture_events.jsonl
xau-quote-costs outputs/fixture_quotes.csv --out outputs/fixture_costs.json
xau-replay book examples/microstructure/events.csv
```

[日本語の利用ガイド](docs/USAGE_JA.md)では、デモ口座の接続、スプレッドのパーセンタイル、配信間隔の空白、模擬注文の再生を説明しています。独立した C++17 マッチングエンジンは価格・時間優先と IOC（即時に成立する分だけ約定し、残りを取り消す注文）を扱います。

```bash
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel
ctest --test-dir build/goldbook -C Release --output-on-failure
```

## ディレクトリ構成

| パス | 内容 |
| --- | --- |
| [`xaubot/`](xaubot/) | ローソク足の取り込み、モデル、ウォークフォワード検証、シミュレーション、レポート |
| [`microstructure/`](microstructure/) | 読み取り専用の気配値取得、コスト分析、決定的なリプレイ |
| [`hft_cpp/`](hft_cpp/) | C++17 マッチングエンジン、テスト、ベンチマーク |
| [`config/`](config/) | 既定の研究設定 |
| [`examples/`](examples/) | 合成入力、生成済みレポート、リプレイ用のサンプル |
| [`docs/`](docs/) | 使い方、研究手法、検証記録 |
| [`runtime/`](runtime/) | コンテナーとローカル実行 |
| [`scripts/`](scripts/) と [`tests/`](tests/) | リリース確認と回帰テスト |

リポジトリの構成は [ai_quant_trade](https://github.com/charliedream1/ai_quant_trade) を参考にしています。

## ドキュメント

- [日本語の利用ガイド](docs/USAGE_JA.md)
- [研究設計](docs/RESEARCH_DESIGN.md)、[書籍と実装の対応表](docs/BOOK_MAPPING.md)、[過去データの扱い](docs/HISTORICAL_DATA.md)（英語）
- [検証記録](docs/VALIDATION.md)、[研究ガイド PDF](docs/XAUUSD_M15_Research_Guide.pdf)（英語）
- [コントリビューション](CONTRIBUTING.md)、[リリース手順](docs/RELEASING.md)、[変更履歴](CHANGELOG.md)、[ライセンス](LICENSE)（英語）
