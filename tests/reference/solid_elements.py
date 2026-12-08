"""Compare the native volume, surface and Part paths with the pinned Python implementation."""

from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import torch


REVISION = "243499660ec8548c0cbec2ae74115e40b2d2f6b1"
NODE_COUNTS = (4, 6, 8, 10, 15, 20)


class Fixture(torch.nn.Module):
    """Named tensor buffers readable by both Python and LibTorch."""

    def forward(self, x):
        return x


def extract_reference(directory):
    paths = [
        "src/torchfea/interfaces.py",
        "src/torchfea/model/elements",
        "src/torchfea/model/part.py",
        "src/torchfea/model/obj_base.py",
        "src/torchfea/utils",
        *(f"examples/element_test/C3D{n}.inp" for n in NODE_COUNTS),
    ]
    archive = directory / "reference.tar"
    subprocess.run(
        ["git", "archive", f"--output={archive}", REVISION, *paths],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    # Import the numerical modules without launching the full CAD and UI package.
    for package in ["torchfea", "torchfea/model"]:
        (directory / "src" / package / "__init__.py").touch()
    sys.path.insert(0, str(directory / "src"))
    torch.set_default_dtype(torch.float64)


def read_two_elements(path, node_count):
    lines = path.read_text().splitlines()
    node_start = next(i for i, line in enumerate(lines) if line.strip().lower() == "*node") + 1
    elem_start = next(
        i for i in range(node_start, len(lines)) if lines[i].strip().lower().startswith("*element,")
    )
    coordinates = {}
    for line in lines[node_start:elem_start]:
        if line.startswith("*"):
            continue
        node_id, *xyz = line.split(",")
        coordinates[int(node_id)] = [float(x) for x in xyz]

    connectivity, tags, numbers = [], [], []
    for line in lines[elem_start + 1:]:
        if line.startswith("*"):
            break
        numbers.extend(int(x) for x in line.split(",") if x.strip())
        if len(numbers) == node_count + 1:
            tags.append(numbers[0])
            connectivity.append(numbers[1:])
            numbers = []
        if len(tags) == 2:
            break
    assert len(tags) == 2
    ids = sorted({i for row in connectivity for i in row})
    nodes = torch.tensor([coordinates[i] for i in ids])
    elems = torch.tensor([[ids.index(i) for i in row] for row in connectivity])
    return nodes, elems, torch.tensor(tags)


def write_fixture(directory, n):
    from torchfea.model.elements import initialize_element
    from torchfea.model.elements.materials import LinearElastic, MooneyRivlin
    from torchfea.model.part import Part

    element_type = f"C3D{n}"
    nodes, elems, tags = read_two_elements(directory / "examples/element_test" / f"{element_type}.inp", n)
    U = (0.015 * torch.sin(torch.arange(nodes.numel())).reshape_as(nodes)).requires_grad_()
    R = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    x = torch.tensor(0.8, requires_grad=True)
    block = initialize_element(element_type, tags, elems)
    block.initialize(nodes)
    block.set_materials(MooneyRivlin(x * x, 0.1, 4.5), "a", [0])
    block.set_materials(LinearElastic(1.7, 0.3), "b", [1])
    E = block.potential_Energy(U, R)
    gradU, gradx = torch.autograd.grad(E, (U, x))
    data = dict(
        nodes=nodes, elems=elems, tags=tags, U=U, R=R, E=E, gradU=gradU, gradx=gradx,
        P=block.get_gaussian_points(nodes), d0=block.shape_function_d0_gaussian,
        d1=block.shape_function_d1_gaussian, d2=block.shape_function_d2_gaussian,
        gw=block.gaussian_weight, F=block.get_deformation_gradient(U),
        W=block.get_potential_energy_density(U), v0=block.get_volumn(), v=block.get_volumn(U),
    )
    for i, value in enumerate(block.structural_Force(U, R)):
        data[f"out{i}"] = value
    for i, value in enumerate(block.components_Solid(U)):
        data[f"comp{i}"] = value
    for indices, k in block.extract_boundary_surface_set():
        data[f"face{k}"] = torch.as_tensor(indices)

    part = Part(nodes)
    part.add_element(block)
    part.add_surface_set("faces", [(tags, k) for k in range(block.num_surfaces)])
    part.initialize()
    data["partE"] = part.potential_energy(U, R)
    for i, value in enumerate(part.structural_stiffness(U, R)):
        data[f"partK{i}"] = value
    for i, value in enumerate(part.structural_force(U, R)):
        data[f"partR{i}"] = value
    data["triangles"] = part.surfaces.get_trimesh("faces")
    for i, surface in enumerate(part.surfaces.get_elements("faces")):
        fields = dict(
            e=surface._elems, circ=surface.surf_elems_circ, tri=surface.trimesh,
            det=surface.det_Jacobian, w=surface.gaussian_weight,
            gp=surface.gaussian_points_position(nodes + U), normal=surface.get_gaussian_normal(nodes + U),
        )
        for key, value in fields.items():
            data[f"s{i}{key}"] = value
        for j, value in enumerate(surface.evaluate_shape_functions(torch.tensor([[0.2, 0.3], [-0.15, 0.14]]))):
            data[f"s{i}N{j}"] = value

    fixture = Fixture()
    for key, value in data.items():
        fixture.register_buffer(key, value.detach().contiguous())
    torch.jit.script(fixture).save(str(directory / f"{element_type}.pt"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        extract_reference(directory)
        for node_count in NODE_COUNTS:
            write_fixture(directory, node_count)
        subprocess.run([sys.argv[1], str(directory)], check=True)
