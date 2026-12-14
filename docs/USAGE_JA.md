# インストールから再現まで

[English](USAGE.md) · [简体中文](USAGE_ZH.md) · 日本語 · [プロジェクトのトップへ](../README_JA.md)

## 1. インストールと動作確認

[クイックスタート](../README_JA.md#クイックスタート)に従ってインストールし、`xaubot --version` でバージョンを確認します。ルートで `xaubot demo` を実行し、`outputs/demo/report.html` をブラウザーで開きます。**Model evidence** では学習期間外の成績、**Simulation & costs** ではコスト条件ごとの結果、**Ledger** では個々の判断を確認できます。コマンドのオプション名、レポート画面、出力フィールド名は英語です。

## 2. 実際のデータを用意する

```csv
timestamp,open,high,low,close
```

トロイオンス当たりの米ドルで表した XAU/USD 現物の価格を使います。各行は 15 分足 1 本です。`2025-01-06T12:00:00Z` のようにタイムゾーンを付け、足の開始時刻を指定します。行は時刻の昇順で重複なく並べます。週末や休場による空白はそのまま残します。OHLC には有限の正数を使い、始値と終値は安値と高値の範囲に収めます。末尾の未確定足は除外できます。途中に未確定足がある場合はエラーになります。

任意列として `symbol,bid_open,ask_open,bid_close,ask_close,complete,volume,source` を追加できます。`symbol` を含める場合は `XAU_USD` を指定し、bid は ask 以下にします。既定設定では学習に使える行が 3,000 件以上必要です。特徴量の計算用に前の期間を用意し、テスト用の期間も確保してください。実験ごとに出力先を分けると、設定と結果が混ざりません。

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

### OANDA からの取得と監視

ローカルの環境変数に `OANDA_API_TOKEN` を設定します。口座別エンドポイントを使うときは `OANDA_ACCOUNT_ID` も設定します。価格ストリームの記録には両方が必要です。`practice` はデモ口座、`live` は本番口座の価格エンドポイントを選びます。どちらも読み取り専用です。

```bash
xaubot fetch-oanda --count 15000 --environment practice --out data/xauusd_m15.csv
xaubot monitor --environment practice --count 15000 --cycles 0 --out outputs/monitor
```

ダウンロード後は、前の節にある `xaubot run` で CSV を読み込めます。監視コマンドは実行中にレポートを更新します。既定では 15 分足の境界直後に新しい確定足を確認し、予測を `forward_research_log.jsonl` に追記します。新しい足がないときは既存の予測が期限切れか確認します。停止するには Ctrl+C を押します。リリース時は模擬応答で取得を検証しているため、実口座への接続はご利用の環境で確認してください。

## 3. 経済指標とイベントを加える

マクロ経済データの CSV 列は `series,observation_time,available_at,value` です。`observation_time` は観測時点、`available_at` は公表または改定によって実際に使えるようになった時点です。いずれもタイムゾーンを付けます。過去の検証には、その時点で入手できた値を使ってください。

イベントの CSV 列は `timestamp,name,source` です。公表時刻はソースで確認し、現地のタイムゾーンと夏時間に従って変換します。既定の除外期間はイベントの 30 分前から 15 分後までです。カレンダーの確認範囲を指定する JSON には `coverage_start`、`coverage_end`、`verified_at`、`source` を含めます。予測上の保有期間とその前後の余裕をカバーし、確認から 24 時間以内である必要があります。カレンダーが不足していても履歴検証は実行できます。その場合、既定では最新予測に保留が付きます。

```bash
xaubot run --csv data/xauusd_m15.csv --macro data/macro.csv --events data/events.csv --calendar-meta data/calendar_coverage.json --out outputs/with_context
```

## 4. レポートを読む

足 `t` の確定後に、その次の始値 `open[t+1]` からさらに次の始値 `open[t+2]` までのリターンをベーシスポイントで予測します。欠損区間をまたぐ目的変数は除外します。方向モデルはリターンが正になる確率を推定し、Brier スコアと対数損失で学習時の基準と比較します。リスクモデルの出力はリターンの絶対値の推定です。

まずリッジ回帰との比較を読み、次にコスト条件別の結果を確認します。買いの仮想ポジションは ask で入り bid で出ます。売りポジションは bid で入り ask で出ます。気配値がない場合の既定値は、スプレッド 2.0 bp、片道スリッページ 0.5 bp、追加の余裕 1.0 bp です。スプレッドとスリッページは 1 倍、1.5 倍、2 倍の条件で比較します。翌日への持ち越しコスト、約定遅延、市場インパクトは対象外です。

| 状態 | 意味 |
| --- | --- |
| `SYNTHETIC_DEMO` | 合成データでの試行 |
| `RESEARCH_BLOCKED` | データ品質、鮮度、根拠などの条件を満たさず保留 |
| `RESEARCH_ONLY` | 設定された研究上の条件を満たし、追加検証の対象にできる |

最適化の実験は、前半のデータに差分進化と GARCH 診断を適用し、後半を学習から除外します。

```bash
xaubot optimizer-study --csv examples/demo/SYNTHETIC_xauusd_m15.csv --budget 8 --out outputs/optimizer_study.json
```

## 5. 気配値を記録して注文を再生する

[トップページ](../README_JA.md#気配値の取得とリプレイ)のサンプルはオフラインで動作します。実際の気配値を記録するときは OANDA の環境変数を設定してから実行します。

```bash
xau-capture-quotes --environment practice --seconds 120 --max-prices 1000 --out data/practice_quotes.csv --events data/practice_events.jsonl
xau-quote-costs data/practice_quotes.csv --out outputs/practice_costs.json
xau-replay quotes data/practice_quotes.csv
```

デモ口座、実口座、合成データの出力先は分けてください。記録には配信元の時刻とローカルでの受信時刻を別々に保存します。コスト分析ではスプレッドの p50、p95、p99、気配値の配信間隔、15 分足の境界付近の気配値から求めたコストを確認できます。OANDA のフィードは口座ごとに抽出された気配値です。模擬注文のファイルは `sequence,operation,order_id,side,price_ticks,quantity` で構成し、`xau-replay book` で再生します。気配値の仕様と C++17 シミュレーターについては[英語の技術ガイド](LIVE_QUOTES_AND_CPP_ENGINE.md)を参照してください。

## 6. Docker、検証、リリース

```bash
docker build -t mcnelis-neural-net:1.0.0 .
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" --mount "type=bind,source=$PWD/outputs,target=/work/outputs" mcnelis-neural-net:1.0.0
```

この例は macOS と Linux 向けです。手元のデータを使う場合は入力ディレクトリを読み取り専用で `/work/data` にマウントし、イメージ名の後ろに `run --csv data/xauusd_m15.csv --out outputs/gold` を追加します。OANDA の認証情報が必要なときはローカルの環境変数ファイルを `--env-file` で指定できます。Compose の使い方は[実行環境ガイド](../runtime/README.md)にあります。

開発時は `uv sync --locked`、`uv run --locked python -m unittest discover -s tests`、`uv run --locked python scripts/smoke_test.py` で検証できます。GitHub Releases で wheel、ソース配布物、`SHA256SUMS.txt` を入手できます。同じディレクトリに置いて `sha256sum --check SHA256SUMS.txt` を実行すると検証できます。メンテナー向けの手順は[リリースガイド](RELEASING.md)にあります。
