# McNelis Neural Net

[English](README.md) · 简体中文 · [日本語](README_JA.md)

McNelis Neural Net 是一套研究现货黄金兑美元（XAU/USD）的工具。导入 15 分钟 K 线后，程序会用各模型未见过的数据，将神经网络预测与岭回归基线进行比较。报告可以用来查看模型在哪些时段表现较好、模拟持仓产生了多少成本，以及最新预测是否因数据过旧或证据不足而被标记为不可用。

模型参考 Paul D. McNelis 的《Neural Networks in Finance》。项目还提供报价记录、点差分析和独立的撮合模拟器，供市场微观结构研究使用。OANDA 接口只读取行情。示例数据为人工生成，真实黄金市场上的预测优势尚未得到验证。

[快速开始](#快速开始) · [使用自己的数据](#使用自己的数据) · [报价采集与回放](#报价采集与回放) · [文档](#文档)

## 快速开始

使用 Python 3.11–3.14，在克隆或解压后的项目根目录运行。Windows 用户可在 PowerShell 中用 `.venv\Scripts\Activate.ps1` 激活虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
xaubot demo
```

在浏览器里打开 `outputs/demo/report.html`。先在 **Model evidence** 比较模型与基线，再到 **Simulation & costs** 查看点差和滑点增加后的结果。程序也会写出 CSV 与 JSON 文件，方便复查或做进一步分析。

可以下载[预生成报告](examples/demo/report.html)，或从 [GitHub Releases](https://github.com/adityamourya-hub/mcnelis-neural-net/releases) 安装 wheel。安装完成后，示例可以离线运行。[中文使用手册](docs/USAGE_ZH.md)包含 Docker 和本地运行方法。

## 使用自己的数据

```bash
xaubot run --csv data/xauusd_m15.csv --config config/m15.json --out outputs/gold
```

请使用已收盘的 XAU/USD 现货 K 线。必填列为 `timestamp,open,high,low,close`。时间戳必须包含时区，并指向 K 线开始时刻。如果有买卖报价，也请提供相应的列。报告会标明成本使用的是实际报价还是模型假设。

默认设置需要至少 3,000 条可用于训练的记录，外加特征预热和测试区间。[中文使用手册](docs/USAGE_ZH.md)介绍数据格式、OANDA 下载、宏观发布数据、事件日历和定时监测。

| 输出文件 | 内容 |
| --- | --- |
| `report.html` | 样本外评分、成本情景和模拟台账 |
| `metrics.json` | 验证区间、诊断结果、配置假设和输入哈希 |
| `latest_research.json` | 最新预测区间、状态和阻止使用的原因 |
| `predictions.csv` | 样本外预测值和实际目标值 |
| `simulation_ledger.csv` | 模拟成交、费用和跳过原因 |
| `config_used.json` | 本次运行使用的配置 |

## 报价采集与回放

在项目根目录运行以下示例。使用随附的测试数据，无需账号或密钥。

```bash
xau-capture-quotes --fixture examples/microstructure/oanda_fixture.jsonl --out outputs/fixture_quotes.csv --events outputs/fixture_events.jsonl
xau-quote-costs outputs/fixture_quotes.csv --out outputs/fixture_costs.json
xau-replay book examples/microstructure/events.csv
```

[中文使用手册](docs/USAGE_ZH.md)介绍如何连接模拟账户、分析点差分位数和报价中断，以及回放模拟订单。独立的 C++17 撮合引擎支持价格优先、同价时间优先及即时成交否则取消（IOC）。

```bash
cmake -S hft_cpp -B build/goldbook -DCMAKE_BUILD_TYPE=Release
cmake --build build/goldbook --parallel
ctest --test-dir build/goldbook -C Release --output-on-failure
```

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [`xaubot/`](xaubot/) | K 线读取、模型、滚动验证、模拟和报告 |
| [`microstructure/`](microstructure/) | 只读报价采集、成本分析和确定性回放 |
| [`hft_cpp/`](hft_cpp/) | C++17 撮合引擎、测试和基准测试 |
| [`config/`](config/) | 默认研究配置 |
| [`examples/`](examples/) | 合成数据、生成好的报告和回放示例 |
| [`docs/`](docs/) | 使用说明、研究方法和验证记录 |
| [`runtime/`](runtime/) | 容器和本地运行说明 |
| [`scripts/`](scripts/) 与 [`tests/`](tests/) | 发布验收和回归测试 |

项目目录组织参考了 [ai_quant_trade](https://github.com/charliedream1/ai_quant_trade)。

## 文档

- [中文使用手册](docs/USAGE_ZH.md)
- [研究设计](docs/RESEARCH_DESIGN.md)、[书籍章节与代码对照](docs/BOOK_MAPPING.md)和[历史数据分析](docs/HISTORICAL_DATA.md)（英文）
- [验证记录](docs/VALIDATION.md)和[研究指南 PDF](docs/XAUUSD_M15_Research_Guide.pdf)（英文）
- [贡献指南](CONTRIBUTING.md)、[发布流程](docs/RELEASING.md)、[版本记录](CHANGELOG.md)及[许可证](LICENSE)（英文）
