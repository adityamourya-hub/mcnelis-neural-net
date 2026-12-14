# Run McNelis Neural Net

The CLI writes files beneath its current directory by default. Use a distinct output directory for each experiment so that reports and model settings stay together.

## Container demo

From the repository root with Docker running:

```bash
docker build -t mcnelis-neural-net:1.0.0 .
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/outputs,target=/work/outputs" \
  mcnelis-neural-net:1.0.0
```

Open `outputs/demo/report.html` on your host. With Docker Compose on macOS or Linux, the equivalent command is `LOCAL_UID=$(id -u) LOCAL_GID=$(id -g) docker compose run --build --rm research` after creating `outputs/`.

## Use a local CSV

Mount the input directory read-only. In this example, the host file is `data/xauusd_m15.csv`.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/data,target=/work/data,readonly" \
  --mount "type=bind,source=$PWD/outputs,target=/work/outputs" \
  mcnelis-neural-net:1.0.0 run --csv data/xauusd_m15.csv --out outputs/gold
```

For authenticated OANDA commands, pass a private environment file with `--env-file`. See the [research workflows](../docs/USAGE.md#optional-oanda-candle-download) for the expected variables and candle-fetching options. The [stream guide](../docs/LIVE_QUOTES_AND_CPP_ENGINE.md) covers capturing quotes. The container includes the Python CLIs. Build the C++ engine with CMake if you need the matching simulator.
