"""Check legacy conversion through the main TorchFEA executable."""

import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    """Verify conversion, native readback and protection of existing files."""
    cli, fixture = map(Path, sys.argv[1:])

    def run(*args, code=0):
        """Run one CLI command and check its exit status."""
        result = subprocess.run(
            [cli, *args],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
        assert result.returncode == code, (args, result.stdout, result.stderr)
        return result.stdout

    with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)
        source = root / "legacy model"
        source.write_bytes(fixture.read_bytes())
        output = root / "新模型"
        assert "--convert INPUT OUTPUT" in run("--help")
        run("--convert", source, code=2)
        run("--convert", source, output, "--check", code=2)
        run("--convert", source, output)
        assert set(root.iterdir()) == {source, output}
        assert "legacy" in run(output, "--info")
        assert "GC=" in run(output, "--check")
        saved = output.read_bytes()
        run("--convert", source, output, code=4)
        run("--convert", source, source, code=4)
        assert source.read_bytes() == fixture.read_bytes()
        assert output.read_bytes() == saved
        run("--convert", output, root / "invalid.tfea", code=1)
        assert not (root / "invalid.tfea").exists()


if __name__ == "__main__":
    main()
