"""Verify byte-identical native read/write for the fixed revision's complete Abaqus corpus."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from solid_elements import REVISION


def main(executable):
    root = Path(__file__).resolve().parents[2]
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REVISION, "examples"],
                                    cwd=root, text=True).splitlines()
    names = [name for name in names if name.lower().endswith(".inp")]
    assert names
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        archive = directory / "decks.tar"
        subprocess.run(["git", "archive", f"--output={archive}", REVISION, *names], cwd=root, check=True)
        with tarfile.open(archive) as source:
            source.extractall(directory, filter="data")
        special = directory / "legacy.inp"
        special.write_bytes(b'\xef\xbb\xbf** legacy \xff\r\n*Include, input="a,b"\r\n*Example,\r\n Flag\r\n<Z>\n*End Step')
        subprocess.run([executable, directory, special, *(directory / name for name in names)], check=True)
        print(f"Checked {len(names)} repository input decks and one mixed-encoding fixture.")


if __name__ == "__main__":
    main(sys.argv[1])
