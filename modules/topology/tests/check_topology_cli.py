"""Solve an archived topology model without constructing any module objects in the caller."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    """Solve the topology model with its stored load steps."""
    cli, model = sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "results"
        subprocess.run([cli, model, "-o", output], check=True, timeout=90)
        summary = json.loads((output / "summary.json").read_bytes())
        assert summary["success"] and len(summary["steps"]) == 2
        assert {path.stem for path in output.glob("*.tres")} == {"a", "b"}


if __name__ == "__main__":
    main()
