# 从安装到复现

[English](USAGE.md) · 简体中文 · [日本語](USAGE_JA.md) · [返回项目首页](../README_ZH.md)

## 1. 安装与检查

按照[快速开始](../README_ZH.md#快速开始)安装后，用 `xaubot --version` 核对版本。从仓库根目录执行 `xaubot demo`，在浏览器打开 `outputs/demo/report.html`。报告的 **Model evidence** 显示样本外模型比较，**Simulation & costs** 显示成本情景，**Ledger** 可以查看每次模拟决策。命令参数、报告界面和输出字段使用英文。

## 2. 准备真实行情

```csv
timestamp,open,high,low,close
```

使用 XAU/USD 现货报价，单位为美元／金衡盎司。每条记录对应一根 15 分钟 K 线，时间为该 K 线的开始时刻，例如 `2025-01-06T12:00:00Z`。按时间升序排列，保留周末和停市造成的缺口，避免重复时间。OHLC 必须是有限正数，且开盘价、收盘价均处于最低价和最高价之间。程序允许删除末尾尚未收盘的 K 线；数据中间出现未收盘记录会报错。

可选列有 `symbol,bid_open,ask_open,bid_close,ask_close,complete,volume,source`。`symbol` 如有填写，必须为 `XAU_USD`。买入报价（bid）不得高于卖出报价（ask）。默认设置需要 3,000 条可训练记录，还需留出特征预热和测试数据。建议每次实验使用独立的输出目录。

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

### 从 OANDA 下载和监测

在本地进程环境中设置 `OANDA_API_TOKEN`。如使用账户端点，还需设置 `OANDA_ACCOUNT_ID`。实时流采集需要同时设置两项。请使用自己有权限的账户。`practice` 指模拟账户行情端点，`live` 指真实账户行情端点。两者均只访问价格。

```bash
xaubot fetch-oanda --count 15000 --environment practice --out data/xauusd_m15.csv
xaubot monitor --environment practice --count 15000 --cycles 0 --out outputs/monitor
```

下载完成后，使用上一节的 `xaubot run` 读取保存的 CSV。监测只在进程运行时刷新报告，默认在每个 15 分钟边界后检查已收盘的 K 线。有新数据时，它将预测追加至 `forward_research_log.jsonl`。没有新数据时，它检查旧预测是否已经过期。按 Ctrl+C 停止。下载和流式采集在发布时使用模拟响应验证；真实账号访问需在用户环境验证。

## 3. 加入宏观和事件数据

宏观 CSV 的列为 `series,observation_time,available_at,value`。`observation_time` 是指标对应的观察时点，`available_at` 是数据或修正值真正发布、可以使用的时点。两个字段都要带时区。用当时可见的版本做历史复现，避免将后来发布的修正值提前加入训练数据。

事件 CSV 的列为 `timestamp,name,source`。使用来源提供的发布时间并按当地时区和夏令时规则换算。默认限制窗口为事件前 30 分钟至事件后 15 分钟。填写日历覆盖信息时，JSON 包含 `coverage_start`、`coverage_end`、`verified_at` 及 `source`。覆盖范围需包含预测持有区间及其前后限制窗口，核验时间距当前不得超过 24 小时。覆盖有缺口时仍可运行历史研究，但最新预测默认会被阻止使用。

```bash
xaubot run --csv data/xauusd_m15.csv --macro data/macro.csv --events data/events.csv --calendar-meta data/calendar_coverage.json --out outputs/with_context
```

## 4. 解读模型报告

在第 `t` 根 K 线收盘后，程序预测从 `open[t+1]` 到 `open[t+2]` 的单根 15 分钟收益，以基点表示。跨越缺口的目标会被排除。方向模型估计收益为正的概率，可以对照 Brier 分数和对数损失查看表现。风险模型预测的是绝对收益，单位也是基点。

横向比较模型与岭回归基线，再查看成本情景。多头用 ask 进场、bid 出场；空头用 bid 进场、ask 出场。缺少报价时，默认假设点差 2.0 基点，每侧滑点 0.5 基点，额外余量 1.0 基点。这些值可以在配置中修改。程序将点差和滑点按 1 倍、1.5 倍、2 倍进行比较。模拟不包含隔夜融资、成交延迟或市场冲击。

| 状态 | 含义 |
| --- | --- |
| `SYNTHETIC_DEMO` | 输入为合成数据 |
| `RESEARCH_BLOCKED` | 至少一项数据质量、时限或证据检查未通过 |
| `RESEARCH_ONLY` | 满足当前研究配置中的检查条件，可进入后续验证 |

可选的优化研究会在较早的样本上运行差分进化和 GARCH 诊断，并保留较晚的数据。

```bash
xaubot optimizer-study --csv examples/demo/SYNTHETIC_xauusd_m15.csv --budget 8 --out outputs/optimizer_study.json
```

## 5. 记录报价并回放订单

[首页](../README_ZH.md#报价采集与回放)的示例完全离线。需要实际采集时，在设置好 OANDA 环境变量后运行：

```bash
xau-capture-quotes --environment practice --seconds 120 --max-prices 1000 --out data/practice_quotes.csv --events data/practice_events.jsonl
xau-quote-costs data/practice_quotes.csv --out outputs/practice_costs.json
xau-replay quotes data/practice_quotes.csv
```

分别记录模拟账户、真实账户和合成报价，避免混入同一文件。采集器区分供应商时间与本地接收时间。成本报告给出点差的 p50、p95、p99、报价间隔和 M15 边界处的报价成本。OANDA 提供的是特定账户的采样报价。模拟订单回放则使用独立的 `sequence,operation,order_id,side,price_ticks,quantity` 文件；`xau-replay book` 可重放这些事件。C++17 撮合测试、报价字段和限制详见[英文工程指南](LIVE_QUOTES_AND_CPP_ENGINE.md)。

## 6. Docker、验证与发布

```bash
docker build -t mcnelis-neural-net:1.0.0 .
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" --mount "type=bind,source=$PWD/outputs,target=/work/outputs" mcnelis-neural-net:1.0.0
```

这是 macOS 和 Linux 的用法。用真实数据运行时，将输入目录以只读方式挂载至 `/work/data`，并在镜像名后加上 `run --csv data/xauusd_m15.csv --out outputs/gold`。如果需要账户连接，Docker 支持用 `--env-file` 引用本地私密环境文件。[容器说明](../runtime/README.md)也包含 Compose 命令。

开发时运行 `uv sync --locked`、`uv run --locked python -m unittest discover -s tests` 和 `uv run --locked python scripts/smoke_test.py`。GitHub Releases 提供 wheel、源码包和 `SHA256SUMS.txt`。将文件下载到同一目录后，可用 `sha256sum --check SHA256SUMS.txt` 核对。[发布流程](RELEASING.md)列出了维护者构建和发布版本的步骤。
