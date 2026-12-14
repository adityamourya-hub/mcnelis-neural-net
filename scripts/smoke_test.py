"""Exercise the installed CLIs from an empty working directory."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "microstructure"


def run(directory, *command):
    result = subprocess.run(command, cwd=directory, check=True, text=True,
                            stdout=subprocess.PIPE)
    return result.stdout


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    with TemporaryDirectory(prefix="xau-smoke-") as tmp:
        work = Path(tmp)
        require(run(work, "xaubot", "--version").strip().startswith("xaubot "),
                "CLI did not report its release version")
        run(work, "xaubot", "demo")
        demo = work / "outputs" / "demo"
        latest = json.loads((demo / "latest_research.json").read_text(encoding="utf-8"))
        require(latest["status"] == "SYNTHETIC_DEMO", "Demo provenance was lost")
        require((demo / "report.html").stat().st_size > 0, "Demo report is missing")

        fixture = FIXTURES / "oanda_fixture.jsonl"
        capture = json.loads(run(
            work, "xau-capture-quotes", "--fixture", str(fixture),
            "--out", "quotes.csv", "--events", "events.jsonl",
        ))
        require(capture["result"]["prices_written"] > 0, "No fixture quotes recorded")
        costs = json.loads(run(work, "xau-quote-costs", "quotes.csv", "--out", "costs.json"))
        require(costs["source_type"] == capture["source"], "Quote provenance was lost")
        require((work / "costs.json").is_file(), "Quote cost report is missing")
        replay = json.loads(run(work, "xau-replay", "book", str(FIXTURES / "events.csv")))
        require(replay["events"] > 0 and replay["executions"], "Replay produced no fills")

        copy = work / "fixture.jsonl"
        copy.write_bytes(fixture.read_bytes())
        collision = subprocess.run(
            ["xau-capture-quotes", "--fixture", str(copy), "--out", "other.csv",
             "--events", str(copy)],
            cwd=work, text=True, capture_output=True, timeout=10,
        )
        require(collision.returncode == 2, "Capture accepted its input as an output")
        require(copy.read_bytes() == fixture.read_bytes(), "Capture modified its input")
    print("Installed demo, quote capture, cost report, and replay passed.")


if __name__ == "__main__":
    main()
