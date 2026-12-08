"""Run the pinned five-link chain, then solve the same generated meshes in the native kernel."""
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
import tempfile

import torch
from solid_elements import Fixture, REVISION


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        archive = directory / "chain.tar"
        example = "examples/joint_chain_test/joint_chain_gravity.py"
        subprocess.run(["git", "archive", f"--output={archive}", REVISION, "src/torchfea", example],
                       cwd=Path(__file__).resolve().parents[2], check=True)
        with tarfile.open(archive) as source:
            source.extractall(directory, filter="data")
        sys.path.insert(0, str(directory / "src"))
        controller, result = runpy.run_path(str(directory / example))["solve_and_report"](show_plot=False)
        assert result.converged and result.GC.numel() == 28
        fixture = Fixture()
        fixture.register_buffer("solution", result.GC)
        for i in range(5):
            part = controller.assembly._parts[f"link-part-{i}"]
            block = part.elems["C3D4"]
            for key, value in (("nodes", part.nodes), ("cells", block._elems), ("labels", block._elems_index),
                               ("all", torch.as_tensor(part.set_nodes["all"]))):
                fixture.register_buffer(f"{key}{i}", value.detach().clone())
        torch.jit.script(fixture).save(str(directory / "chain.pt"))
        subprocess.run([sys.argv[1], directory / "chain.pt"], check=True)
