"""Run the installed-style CLI in an isolated directory with success and cutback fixtures."""

import json
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def main():
    """Check stored load steps, solver outputs and partial results."""
    cli, beam, partial = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def run(*args, code=0):
            """Run one command in the isolated output directory."""
            proc = subprocess.run(
                [cli, *args],
                cwd=root,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=90,
                check=False,
            )
            assert proc.returncode == code, (
                args,
                proc.returncode,
                proc.stdout,
                proc.stderr,
            )
            return proc.stdout

        model = root / "my beam.tfea"
        model.write_bytes(beam.read_bytes())
        version, torch_version = (
            run("--version").strip().split(" (built with LibTorch ")
        )
        assert cli.name.startswith(f"torchfea-{version.removeprefix('TorchFEA ')}-")
        assert cli.name.removesuffix(".exe").endswith(
            f"-torch{torch_version.removesuffix(')')}"
        )
        help_text = run("--help")
        assert f"Usage: {cli.name} MODEL.tfea" in help_text and "--devices" in help_text
        assert "bend  <- preload" in run(model, "--info")
        assert "GC=" in run(model, "--check", "--device", "cpu")
        assert not (root / "my beam").exists()
        run(model, "--device", "gpu", code=2)
        run(model, "--info", "--export", "vtu", code=2)
        run("missing.tfea", code=1)
        run(model, "--log", model, code=4)
        assert model.read_bytes() == beam.read_bytes()
        unicode_model = root / "悬臂梁.tfea"
        unicode_model.write_bytes(beam.read_bytes())
        run(unicode_model, "--quiet")
        assert (root / "悬臂梁/bend.tres").exists()

        assert not run(model, "--quiet", "--export", "vtu")
        output = root / "my beam"
        assert "iter:" in (output / "my beam.log").read_text()
        report = json.loads((output / "summary.json").read_bytes())
        assert Path(report["model"]) == model
        assert report["success"] and len(report["steps"]) == 2
        assert report["steps"][1]["parent"] == "preload"
        for step in report["steps"]:
            assert step["converged"] and step["factor"] == 1 and step["device"] == "cpu"
            with zipfile.ZipFile(output / step["result"]) as archive:
                assert archive.testzip() is None
        piece = ET.parse(output / "bend.vtu").find(".//Piece")
        assert piece.attrib == {"NumberOfCells": "10", "NumberOfPoints": "44"}
        fields = {
            a.get("Name"): list(map(float, a.text.split()))
            for a in piece.iter("DataArray")
        }
        assert len(fields["Displacement"]) == 132
        assert abs(min(fields["Displacement"][2::3]) + 0.00463958) < 1e-6
        assert fields["types"] == [12] * 10
        assert fields["offsets"][-1] == len(fields["connectivity"]) == 80
        for name in ("GreenLagrangeStrain", "FirstPiolaStress"):
            assert len(fields[name]) == 90 and all(map(math.isfinite, fields[name]))
        run(model, code=4)

        run(
            partial,
            "-o",
            "partial",
            "-d",
            "cpu",
            "cpu",
            "--log",
            "jobs.log",
            "--export",
            "vtu",
            code=3,
        )
        incomplete = root / "partial"
        report = json.loads((incomplete / "summary.json").read_bytes())
        assert not report["success"] and "worker=" in (root / "jobs.log").read_text()
        assert [s["status"] for s in report["steps"]] == [
            "converged",
            "incomplete",
            "skipped",
            "converged",
            "incomplete",
        ]
        assert report["steps"][1]["factor"] == 0.25
        assert report["steps"][2]["device"] is None
        assert (incomplete / "skipped.tres").is_file() and not (
            incomplete / "skipped.vtu"
        ).exists()

        if "TORCHFEA_LIBRARY" in os.environ:
            import torch
            import torchfea as fe

            controller = fe.load_model(model)
            for expected in controller.solve():
                actual = fe.StaticResult.load(output / (expected.name + ".tres"))
                assert actual.model_hash == expected.model_hash
                torch.testing.assert_close(actual.gc, expected.gc)
            skipped = fe.StaticResult.load(incomplete / "skipped.tres")
            assert skipped.gc is None and skipped.accepted_condition is None
            child = fe.StaticResult.load(incomplete / "child.tres")
            pressure = child.accepted_condition.load_parameters["p"].pressure.item()
            assert math.isclose(pressure, 0.001 + 0.06 * child.factor)
            for name in ("../escape", 'a"b', "BEND", "aux", "step-3"):
                controller.solver.add_step(
                    fe.WorkCondition(name, {"body": fe.BodyForceParameters([0, 0, 0])})
                )
            unsafe = root / "unsafe.tfea"
            controller.save_model(unsafe)
            run(unsafe, "--quiet")
            steps = json.loads((root / "unsafe/summary.json").read_bytes())["steps"]
            assert len({s["result"].lower() for s in steps}) == 7
            for step in steps:
                assert Path(step["result"]).name == step["result"]
                loaded = fe.StaticResult.load(root / "unsafe" / step["result"])
                assert loaded.name == step["name"]


if __name__ == "__main__":
    main()
