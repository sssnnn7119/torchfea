"""View a saved example and its displacement CSV without running another solve."""

import csv
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

import torchfea as fe

CELL_TYPES = {
    "C3D4": pv.CellType.TETRA,
    "C3D6": pv.CellType.WEDGE,
    "C3D8": pv.CellType.HEXAHEDRON,
    "C3D10": pv.CellType.QUADRATIC_TETRA,
    "C3D15": pv.CellType.QUADRATIC_WEDGE,
    "C3D20": pv.CellType.QUADRATIC_HEXAHEDRON,
}


def main(model: str, screenshot: str | None = None) -> None:
    path = Path(model)
    assembly = fe.load_model(path, devices="cpu").initialize()
    fields = {}
    with path.with_name(f"{path.stem}_displacements.csv").open() as file:
        for row in csv.DictReader(file):
            fields.setdefault(row["instance"], []).append(
                [row[key] for key in ("node_index", "x", "y", "z", "ux", "uy", "uz")]
            )

    plotter = pv.Plotter(off_screen=screenshot is not None)
    plotter.enable_parallel_projection()
    for name, rows in fields.items():
        # The CSV and the working element blocks include generated midside nodes.
        data = np.asarray(rows, dtype=float)
        field = np.empty((len(rows), 6))
        field[data[:, 0].astype(int)] = data[:, 1:]
        part = assembly.get_instance(name).get_part()
        blocks = {}
        for key in part.definition.elements:
            element = part.get_element(key)
            kind = CELL_TYPES[type(element).__name__]
            blocks.setdefault(kind, []).append(element.definition.elems.numpy())
        cells = {kind: np.concatenate(group) for kind, group in blocks.items()}
        displacement = field[:, 3:]
        mesh = pv.UnstructuredGrid(cells, field[:, :3] + displacement)
        mesh["Displacement"] = np.linalg.norm(displacement, axis=1)
        plotter.add_mesh(
            mesh,
            scalars="Displacement",
            show_edges=True,
            edge_opacity=0.3,
            scalar_bar_args={
                "vertical": True,
                "position_x": 0.84,
                "width": 0.12,
                "fmt": "%.2f",
            },
        )
    # Look from the actuator side so the block does not obscure the contact region.
    plotter.view_vector((-1, -2, 0.5), viewup=(0, 0, 1))
    plotter.show(screenshot=screenshot)


if __name__ == "__main__":
    main(*sys.argv[1:])
