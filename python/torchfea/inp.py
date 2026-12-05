"""Typed Abaqus INP models with lossless read/write for unedited records.

Known entities have fixed dataclass fields. Unknown keywords use RawRecord
with an explicit text field so round trips retain all input without pretending
that the finite-element solver implements every Abaqus keyword.
"""

from __future__ import annotations

import ctypes as ct
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np

from ._native import check, lib
from .utils import Rotation

if TYPE_CHECKING:
    from typing import Any, Self

    from .controller import FEAController


def _fields(text: str) -> list[str]:
    """
    Split an INP record into fields while preserving quoted commas.

    Args:
        text: Source text to parse or preserve.

    Returns:
        Fields.
    """
    return [value.strip() for value in re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', text)]


def _option(fields: list[str], name: str, default: str | None = None) -> str | None:
    """
    Look up a named option in a parsed INP header.

    Args:
        fields: Tokens obtained by splitting the INP keyword line.
        name: Name used for registration or lookup.
        default: Value used when the requested option is absent.

    Returns:
        Option.
    """
    for token in fields[1:]:
        key: str
        separator: str
        value: str
        key, separator, value = token.partition("=")
        if key.strip().lower() == name:
            return value.strip().strip('"') if separator else ""
    return default


def _float(text: str) -> float:
    """
    Parse an INP floating-point literal, including Fortran D exponents.

    Args:
        text: Source text to parse or preserve.

    Returns:
        Float.
    """
    return float(text.replace("D", "E").replace("d", "e"))


def _numeric(values: Iterable[float]) -> str:
    """
    Format a sequence of numbers as comma-separated INP data.

    Args:
        values: Values in the order required by the receiving object.

    Returns:
        Sequence of numbers as comma-separated INP data.
    """
    return ", ".join(format(float(value), ".16g") for value in values)


@dataclass(slots=True)
class InpRecord:
    """
    Store an Abaqus keyword and preserve its original text until edited.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        _source_header: Original INP keyword line including its line ending.
        _source_data: Original data and comment lines following the keyword.
        _original_render: Canonical text captured when the record was read.
    """

    keyword: ClassVar[str] = ""
    known_parameters: ClassVar[tuple[str, ...]] = ()
    _source_header: str = field(default="", init=False, repr=False)
    _source_data: list[str] = field(default_factory=list, init=False, repr=False)
    _original_render: str = field(default="", init=False, repr=False)

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return []

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return []

    def _render(self) -> str:
        """
        Render this record from its typed fields and preserved header options.

        Returns:
            Text corresponding to the requested render.
        """
        newline: str = "\r\n" if "\r\n" in self._source_header else "\n"
        fields: list[str] = (
            _fields("".join(self._source_header.splitlines()).lstrip()[1:])
            if self._source_header
            else []
        )
        extra: list[str] = [
            token
            for token in fields[1:]
            if token.partition("=")[0].strip().lower() not in self.known_parameters
        ]
        parameters: list[Any] = []
        for name, value in self.header_values():
            if value is None:
                parameters.append(name)
            else:
                quoted: str = f'"{value}"' if "," in value else value
                parameters.append(f"{name}={quoted}")
        header: str = ", ".join(["*" + self.keyword, *parameters, *extra]) + newline
        return header + "".join(line + newline for line in self.data_lines())

    def bind_source(self, header: str, data: list[str]) -> None:
        """
        Retain the source lines so an unedited record round-trips verbatim.

        Args:
            header: INP keyword line and its options.
            data: Data to parse or restore in the current record.
        """
        self._source_header = header
        self._source_data = list(data)
        self._original_render = self._render()

    def to_text(self) -> str:
        """
        Render the record as INP text, preserving original lines when possible.

        Returns:
            Text corresponding to the requested to text.
        """
        rendered: str = self._render()
        if self._source_header and rendered == self._original_render:
            return self._source_header + "".join(self._source_data)
        comments: list[str] = [
            line for line in self._source_data if line.lstrip().startswith("**")
        ]
        return rendered + "".join(comments)


@dataclass(slots=True)
class RawRecord(InpRecord):
    """
    Opaque, fully preserved input for a keyword without a typed implementation.

    Attributes:
        keyword_name: Original keyword name for a raw record.
        text: Source text to parse or preserve.
    """

    keyword_name: str = ""
    text: str = ""

    @property
    def keyword(self) -> str:
        """
        Keyword.

        Returns:
            Text corresponding to the requested keyword.
        """
        return self.keyword_name

    def to_text(self) -> str:
        """
        Render the record as INP text, preserving original lines when possible.

        Returns:
            Text corresponding to the requested to text.
        """
        return self.text


@dataclass(slots=True)
class Nodes(InpRecord):
    """
    Store the fields of an Abaqus nodes record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        labels: Original labels in input-deck order.
        coordinates: Cartesian coordinates in node-label order.
        node_set: Name of the nodal set within the instance.
    """

    keyword: ClassVar[str] = "NODE"
    known_parameters: ClassVar[tuple[str, ...]] = ("nset",)
    labels: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    coordinates: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    node_set: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [] if self.node_set is None else [("nset", self.node_set)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            f"{label}, {_numeric(point)}"
            for label, point in zip(self.labels, self.coordinates)
        ]


@dataclass(slots=True)
class Elements(InpRecord):
    """
    Store the fields of an Abaqus elements record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        element_type: Abaqus element type identifying the block.
        labels: Original labels in input-deck order.
        connectivity: Node labels for each element in Abaqus connectivity order.
        element_set: Name of the element set referenced by the record.
    """

    keyword: ClassVar[str] = "ELEMENT"
    known_parameters: ClassVar[tuple[str, ...]] = ("type", "elset")
    element_type: str = "C3D4"
    labels: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    connectivity: np.ndarray = field(
        default_factory=lambda: np.empty((0, 4), dtype=np.int64)
    )
    element_set: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("type", self.element_type)] + (
            [] if self.element_set is None else [("elset", self.element_set)]
        )

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        result: list[Any] = []
        for label, nodes in zip(self.labels, self.connectivity):
            entries: list[str] = [str(label), *map(str, nodes)]
            for start in range(0, len(entries), 16):
                result.append(
                    ", ".join(entries[start : start + 16])
                    + ("," if start + 16 < len(entries) else "")
                )
        return result


@dataclass(slots=True)
class NodeSet(InpRecord):
    """
    Store the fields of an Abaqus node set record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
        members: Labels or named sets referenced by this set.
        generate: Whether the members use Abaqus start, end and increment notation.
        instance: Instance that owns the selected mesh region.
    """

    keyword: ClassVar[str] = "NSET"
    known_parameters: ClassVar[tuple[str, ...]] = ("nset", "generate", "instance")
    name: str = ""
    members: list[str] = field(default_factory=list)
    generate: bool = False
    instance: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        result: list[tuple[str, str | None]] = [(self.keyword.lower(), self.name)]
        if self.generate:
            result.append(("generate", None))
        if self.instance is not None:
            result.append(("instance", self.instance))
        return result

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        size: int = 3 if self.generate else 16
        return [
            ", ".join(self.members[i : i + size])
            for i in range(0, len(self.members), size)
        ]

    def numeric_labels(self) -> np.ndarray:
        """
        Expand the set specification into numeric INP labels.

        Returns:
            Numeric labels.
        """
        if self.generate:
            result: Any = [
                np.arange(
                    int(self.members[i]),
                    int(self.members[i + 1]) + 1,
                    int(self.members[i + 2]),
                )
                for i in range(0, len(self.members), 3)
            ]
            return (
                np.unique(np.concatenate(result)) if result else np.empty(0, dtype=int)
            )
        return np.unique(np.asarray(self.members, dtype=np.int64))


@dataclass(slots=True)
class ElementSet(NodeSet):
    """
    Store the fields of an Abaqus element set record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
    """

    keyword: ClassVar[str] = "ELSET"
    known_parameters: ClassVar[tuple[str, ...]] = ("elset", "generate", "instance")


@dataclass(slots=True)
class SurfaceEntry:
    """
    Store the fields of an Abaqus surface entry record.

    Attributes:
        target: Node, element or named region to which the record applies.
        face: Side identifier or face definition within the parent element.
        weight: Relative weight of this surface entry.
    """

    target: str
    face: str = ""
    weight: float | None = None


@dataclass(slots=True)
class Surface(InpRecord):
    """
    Store the fields of an Abaqus surface record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
        surface_type: Abaqus category of the surface definition.
        entries: Rows belonging to this input record in source order.
    """

    keyword: ClassVar[str] = "SURFACE"
    known_parameters: ClassVar[tuple[str, ...]] = ("name", "type")
    name: str = ""
    surface_type: str = "ELEMENT"
    entries: list[SurfaceEntry] = field(default_factory=list)

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("type", self.surface_type), ("name", self.name)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            entry.target
            + (f", {entry.face}" if entry.face else "")
            + (f", {entry.weight:.16g}" if entry.weight is not None else "")
            for entry in self.entries
        ]


@dataclass(slots=True)
class SolidSection(InpRecord):
    """
    Store the fields of an Abaqus solid section record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        element_set: Name of the element set referenced by the record.
        material: Constitutive material assigned to the element region.
        thickness: Section thickness in model length units.
    """

    keyword: ClassVar[str] = "SOLID SECTION"
    known_parameters: ClassVar[tuple[str, ...]] = ("elset", "material")
    element_set: str = ""
    material: str = ""
    thickness: float | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("elset", self.element_set), ("material", self.material)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return ["," if self.thickness is None else format(self.thickness, ".16g")]


@dataclass(slots=True)
class NamedRecord(InpRecord):
    """
    Store the fields of an Abaqus named record record.

    Attributes:
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
    """

    known_parameters: ClassVar[tuple[str, ...]] = ("name",)
    name: str = ""

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("name", self.name)]


@dataclass(slots=True)
class PartDefinition(NamedRecord):
    """
    Store the fields of an Abaqus part definition record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "PART"


@dataclass(slots=True)
class MaterialDefinition(NamedRecord):
    """
    Store the fields of an Abaqus material definition record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "MATERIAL"


@dataclass(slots=True)
class AssemblyDefinition(NamedRecord):
    """
    Store the fields of an Abaqus assembly definition record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "ASSEMBLY"


@dataclass(slots=True)
class StepDefinition(NamedRecord):
    """
    Store the fields of an Abaqus step definition record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        nlgeom: Whether geometric nonlinearity is enabled for the step.
        maximum_increments: Upper bound on the number of step increments.
    """

    keyword: ClassVar[str] = "STEP"
    known_parameters: ClassVar[tuple[str, ...]] = ("name", "nlgeom", "inc")
    nlgeom: bool = False
    maximum_increments: int = 100

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [
            ("name", self.name),
            ("nlgeom", "YES" if self.nlgeom else "NO"),
            ("inc", str(self.maximum_increments)),
        ]


@dataclass(slots=True)
class Elastic(InpRecord):
    """
    Store the fields of an Abaqus elastic record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        young_modulus: Young's modulus of the elastic material.
        poisson_ratio: Poisson's ratio of the elastic material.
    """

    keyword: ClassVar[str] = "ELASTIC"
    young_modulus: float = 1.0
    poisson_ratio: float = 0.3

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [_numeric([self.young_modulus, self.poisson_ratio])]


@dataclass(slots=True)
class Hyperelastic(InpRecord):
    """
    Store the fields of an Abaqus hyperelastic record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        model: Handle to the native model definition.
        order: Highest requested derivative order, from energy through tangent.
        constants: Material constants in the order required by the selected law.
    """

    keyword: ClassVar[str] = "HYPERELASTIC"
    known_parameters: ClassVar[tuple[str, ...]] = (
        "neo hooke",
        "mooney-rivlin",
        "yeoh",
        "ogden",
        "arruda-boyce",
        "polynomial",
        "reduced polynomial",
        "n",
    )
    model: str = "NEO HOOKE"
    order: int = 1
    constants: list[float] = field(default_factory=list)

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [(self.model.lower(), None)] + (
            [("n", str(self.order))]
            if self.model.upper() in {"OGDEN", "POLYNOMIAL", "REDUCED POLYNOMIAL"}
            else []
        )

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            _numeric(self.constants[i : i + 8])
            for i in range(0, len(self.constants), 8)
        ]


@dataclass(slots=True)
class Density(InpRecord):
    """
    Store the fields of an Abaqus density record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        value: Value to store or convert.
    """

    keyword: ClassVar[str] = "DENSITY"
    value: float = 0.0

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [format(self.value, ".16g")]


@dataclass(slots=True)
class Instance(InpRecord):
    """
    Describe the translation and rotation of an Abaqus part instance.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
        part_name: Name of the part definition used by this instance.
        translation: Cartesian translation applied when placing the part.
        rotation: Rotation used to place the part instance.
    """

    keyword: ClassVar[str] = "INSTANCE"
    known_parameters: ClassVar[tuple[str, ...]] = ("name", "part")
    name: str = ""
    part_name: str = ""
    translation: tuple[float, float, float] | None = None
    rotation: tuple[float, float, float, float, float, float, float] | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("name", self.name), ("part", self.part_name)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        rows: list[Any] = []
        if self.translation is not None or self.rotation is not None:
            rows.append(
                _numeric(
                    self.translation
                    if self.translation is not None
                    else (0.0, 0.0, 0.0)
                )
            )
        if self.rotation is not None:
            rows.append(_numeric(self.rotation))
        return rows

    def transform_matrix(self) -> np.ndarray:
        """
        Compose the instance rotation and translation into a placement matrix.

        Returns:
            Transform matrix.
        """
        transform: np.ndarray = np.eye(4)
        if self.translation is not None:
            transform[:3, 3] = self.translation
        if self.rotation is not None:
            values: np.ndarray = np.asarray(self.rotation)
            origin: np.ndarray
            axis: np.ndarray
            origin, axis = values[:3], values[3:6] - values[:3]
            matrix: np.ndarray = (
                Rotation.from_rotvec(
                    axis / np.linalg.norm(axis) * np.radians(values[6])
                )
                .as_matrix()
                .cpu()
                .numpy()
            )
            transform[:3, :3] = matrix
            transform[:3, 3] = matrix @ transform[:3, 3] + origin - matrix @ origin
        return transform


@dataclass(slots=True)
class Static(InpRecord):
    """
    Store the fields of an Abaqus static record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        initial_increment: Load-factor increment attempted at the first continuation
            step.
        time_period: Duration of the analysis step.
        minimum_increment: Smallest permitted load-factor increment after cutback.
        maximum_increment: Largest permitted load-factor increment.
    """

    keyword: ClassVar[str] = "STATIC"
    initial_increment: float = 0.1
    time_period: float = 1.0
    minimum_increment: float | None = None
    maximum_increment: float | None = None

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        values: list[float] = [self.initial_increment, self.time_period]
        if self.minimum_increment is not None:
            values.append(self.minimum_increment)
        if self.maximum_increment is not None:
            values.append(self.maximum_increment)
        return [_numeric(values)]


@dataclass(slots=True)
class BoundaryValue:
    """
    Store the fields of an Abaqus boundary value record.

    Attributes:
        target: Node, element or named region to which the record applies.
        first_dof: First Abaqus degree of freedom included in the boundary.
        last_dof: Last Abaqus degree of freedom included in the boundary.
        value: Value to store or convert.
    """

    target: str
    first_dof: int
    last_dof: int
    value: float = 0.0


@dataclass(slots=True)
class Boundary(InpRecord):
    """
    Store the fields of an Abaqus boundary record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        values: Values in the order required by the receiving object.
    """

    keyword: ClassVar[str] = "BOUNDARY"
    values: list[BoundaryValue] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            f"{v.target}, {v.first_dof}, {v.last_dof}, {v.value:.16g}"
            for v in self.values
        ]


@dataclass(slots=True)
class NodalForce:
    """
    Store the fields of an Abaqus nodal force record.

    Attributes:
        target: Node, element or named region to which the record applies.
        dof: Abaqus component number on which the load acts.
        magnitude: Prescribed magnitude in model units.
    """

    target: str
    dof: int
    magnitude: float


@dataclass(slots=True)
class ConcentratedLoad(InpRecord):
    """
    Store the fields of an Abaqus concentrated load record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        values: Values in the order required by the receiving object.
    """

    keyword: ClassVar[str] = "CLOAD"
    values: list[NodalForce] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [f"{v.target}, {v.dof}, {v.magnitude:.16g}" for v in self.values]


@dataclass(slots=True)
class DistributedForce:
    """
    Store the fields of an Abaqus distributed force record.

    Attributes:
        target: Node, element or named region to which the record applies.
        load_type: Abaqus load designation for the targeted region.
        magnitude: Prescribed magnitude in model units.
    """

    target: str
    load_type: str
    magnitude: float


@dataclass(slots=True)
class DistributedLoad(InpRecord):
    """
    Store the fields of an Abaqus distributed load record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        values: Values in the order required by the receiving object.
    """

    keyword: ClassVar[str] = "DLOAD"
    values: list[DistributedForce] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [f"{v.target}, {v.load_type}, {v.magnitude:.16g}" for v in self.values]


@dataclass(slots=True)
class SurfaceLoad(DistributedLoad):
    """
    Store the fields of an Abaqus surface load record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "DSLOAD"


@dataclass(slots=True)
class Coupling(InpRecord):
    """
    Store the fields of an Abaqus coupling record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
        reference_node: Node label or named node set defining the reference point.
        surface: Named oriented face set on which the operation acts.
    """

    keyword: ClassVar[str] = "COUPLING"
    known_parameters: ClassVar[tuple[str, ...]] = (
        "constraint name",
        "ref node",
        "surface",
    )
    name: str = ""
    reference_node: str = ""
    surface: str = ""

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [
            ("constraint name", self.name),
            ("ref node", self.reference_node),
            ("surface", self.surface),
        ]


@dataclass(slots=True)
class Kinematic(InpRecord):
    """
    Store the fields of an Abaqus kinematic record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        first_dof: First Abaqus degree of freedom included in the boundary.
        last_dof: Last Abaqus degree of freedom included in the boundary.
    """

    keyword: ClassVar[str] = "KINEMATIC"
    first_dof: int = 1
    last_dof: int = 3

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [f"{self.first_dof}, {self.last_dof}"]


@dataclass(slots=True)
class Spring(InpRecord):
    """
    Store the fields of an Abaqus spring record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        element_set: Name of the element set referenced by the record.
        stiffness: Spring stiffness in the selected components.
        first_dof: First Abaqus degree of freedom included in the boundary.
        second_dof: Component of the spring's second endpoint.
    """

    keyword: ClassVar[str] = "SPRING"
    known_parameters: ClassVar[tuple[str, ...]] = ("elset",)
    element_set: str = ""
    stiffness: float = 1.0
    first_dof: int | None = None
    second_dof: int | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("elset", self.element_set)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        dofs: str = "" if self.first_dof is None else str(self.first_dof)
        if self.second_dof is not None:
            dofs += f", {self.second_dof}"
        return [dofs, format(self.stiffness, ".16g")]


@dataclass(slots=True)
class ConnectorSection(InpRecord):
    """
    Store the fields of an Abaqus connector section record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        element_set: Name of the element set referenced by the record.
        connection_type: Connector behavior selected by the input record.
        first_orientation: Name of the first connector orientation.
        second_orientation: Name of the second connector orientation.
    """

    keyword: ClassVar[str] = "CONNECTOR SECTION"
    known_parameters: ClassVar[tuple[str, ...]] = ("elset",)
    element_set: str = ""
    connection_type: str = "JOIN"
    first_orientation: str | None = None
    second_orientation: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("elset", self.element_set)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        result: list[str] = [self.connection_type]
        if self.first_orientation is not None:
            result.append(
                f"{self.first_orientation}, {self.second_orientation or self.first_orientation}"
            )
        return result


@dataclass(slots=True)
class Orientation(InpRecord):
    """
    Store the fields of an Abaqus orientation record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        name: Name used for registration or lookup.
        first_axis: Components of the first local basis direction.
        second_axis: Components used to define the second local direction.
        rotation_axis: Axis about which the additional rotation is applied.
        additional_angle: Additional rotation about the orientation axis.
    """

    keyword: ClassVar[str] = "ORIENTATION"
    known_parameters: ClassVar[tuple[str, ...]] = ("name", "system")
    name: str = ""
    first_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    second_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    rotation_axis: int = 1
    additional_angle: float = 0.0

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("name", self.name), ("system", "RECTANGULAR")]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            _numeric([*self.first_axis, *self.second_axis]),
            f"{self.rotation_axis}, {self.additional_angle:.16g}",
        ]


@dataclass(slots=True)
class MpcValue:
    """
    Store the fields of an Abaqus mpc value record.

    Attributes:
        constraint_type: Abaqus designation of the multipoint constraint.
        nodes: Nodal coordinates in connectivity order.
    """

    constraint_type: str
    nodes: list[str]


@dataclass(slots=True)
class MultiPointConstraint(InpRecord):
    """
    Store the fields of an Abaqus multi point constraint record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        values: Values in the order required by the receiving object.
    """

    keyword: ClassVar[str] = "MPC"
    values: list[MpcValue] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            ", ".join([value.constraint_type, *value.nodes]) for value in self.values
        ]


@dataclass(slots=True)
class Output(InpRecord):
    """
    Store the fields of an Abaqus output record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        output_type: Abaqus output category selected for this request.
        frequency: Number of analysis increments between output requests.
    """

    keyword: ClassVar[str] = "OUTPUT"
    known_parameters: ClassVar[tuple[str, ...]] = ("field", "history", "frequency")
    output_type: str = "FIELD"
    frequency: int | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [(self.output_type.lower(), None)] + (
            [] if self.frequency is None else [("frequency", str(self.frequency))]
        )


@dataclass(slots=True)
class NodeOutput(InpRecord):
    """
    Store the fields of an Abaqus node output record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        variables: Names of the requested output fields.
        node_set: Name of the nodal set within the instance.
    """

    keyword: ClassVar[str] = "NODE OUTPUT"
    known_parameters: ClassVar[tuple[str, ...]] = ("nset",)
    variables: list[str] = field(default_factory=lambda: ["U", "RF"])
    node_set: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [] if self.node_set is None else [("nset", self.node_set)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [", ".join(self.variables)]


@dataclass(slots=True)
class ElementOutput(InpRecord):
    """
    Store the fields of an Abaqus element output record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        variables: Names of the requested output fields.
        element_set: Name of the element set referenced by the record.
    """

    keyword: ClassVar[str] = "ELEMENT OUTPUT"
    known_parameters: ClassVar[tuple[str, ...]] = ("elset",)
    variables: list[str] = field(default_factory=lambda: ["S", "E"])
    element_set: str | None = None

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [] if self.element_set is None else [("elset", self.element_set)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [", ".join(self.variables)]


@dataclass(slots=True)
class SurfaceInteraction(NamedRecord):
    """
    Store the fields of an Abaqus surface interaction record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "SURFACE INTERACTION"


@dataclass(slots=True)
class SurfaceBehavior(InpRecord):
    """
    Store the fields of an Abaqus surface behavior record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        known_parameters: Recognized header parameters regenerated when the record
            is edited.
        pressure_overclosure: Pressure–overclosure relationship requested for contact.
    """

    keyword: ClassVar[str] = "SURFACE BEHAVIOR"
    known_parameters: ClassVar[tuple[str, ...]] = ("pressure-overclosure",)
    pressure_overclosure: str = "HARD"

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [("pressure-overclosure", self.pressure_overclosure)]


@dataclass(slots=True)
class GeneralContact(InpRecord):
    """
    Store the fields of an Abaqus general contact record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
    """

    keyword: ClassVar[str] = "CONTACT"


@dataclass(slots=True)
class ContactPair:
    """
    Store the fields of an Abaqus contact pair record.

    Attributes:
        first_surface: First participating contact surface.
        second_surface: Second participating contact surface.
    """

    first_surface: str
    second_surface: str


@dataclass(slots=True)
class ContactInclusions(InpRecord):
    """
    Store the fields of an Abaqus contact inclusions record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        pairs: Surface pairs participating in the contact definition.
    """

    keyword: ClassVar[str] = "CONTACT INCLUSIONS"
    pairs: list[ContactPair] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [f"{pair.first_surface}, {pair.second_surface}" for pair in self.pairs]


@dataclass(slots=True)
class ContactProperty:
    """
    Store the fields of an Abaqus contact property record.

    Attributes:
        first_surface: First participating contact surface.
        second_surface: Second participating contact surface.
        interaction: Name of the interaction property referenced by the record.
    """

    first_surface: str
    second_surface: str
    interaction: str


@dataclass(slots=True)
class ContactPropertyAssignment(InpRecord):
    """
    Store the fields of an Abaqus contact property assignment record.

    Attributes:
        keyword: Abaqus keyword used in the record header.
        assignments: Property assignments associated with the selected regions.
    """

    keyword: ClassVar[str] = "CONTACT PROPERTY ASSIGNMENT"
    assignments: list[ContactProperty] = field(default_factory=list)

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return [
            f"{value.first_surface}, {value.second_surface}, {value.interaction}"
            for value in self.assignments
        ]


def _parse_record(header: str, data: list[str]) -> InpRecord:
    """
    Parse one keyword line and its data into a typed INP record.

    Args:
        header: INP keyword line and its options.
        data: Data to parse or restore in the current record.

    Returns:
        Parse record.
    """
    fields: list[str] = _fields("".join(header.splitlines()).strip()[1:])
    word: str = fields[0].upper()
    rows: list[list[str]] = [
        _fields(line.strip())
        for line in data
        if line.strip() and not line.lstrip().startswith("**")
    ]
    record: InpRecord
    try:
        if word == "NODE" and rows:
            numbers: list[list[float]] = [[_float(v) for v in row if v] for row in rows]
            record = Nodes(
                np.array([int(row[0]) for row in numbers]),
                np.array([(row[1:4] + [0.0] * 3)[:3] for row in numbers]),
                _option(fields, "nset"),
            )
        elif word == "ELEMENT" and rows:
            entries: list[Any]
            pending: list[Any]
            entries, pending = [], []
            for row in rows:
                pending.extend(int(v) for v in row if v)
                if row[-1]:
                    entries.append(pending)
                    pending = []
            if pending or len({len(row) for row in entries}) != 1:
                raise ValueError("Unsupported connectivity continuation.")
            values: np.ndarray | list[float | None] | list[DistributedForce] = np.array(
                entries, dtype=np.int64
            )
            record = Elements(
                _option(fields, "type", "").upper(),
                values[:, 0],
                values[:, 1:],
                _option(fields, "elset"),
            )
        elif word in {"NSET", "ELSET"}:
            members: list[str] = [v for row in rows for v in row if v]
            if word == "NSET":
                record = NodeSet(
                    _option(fields, "nset", ""),
                    members,
                    _option(fields, "generate") is not None,
                    _option(fields, "instance"),
                )
            else:
                record = ElementSet(
                    _option(fields, "elset", ""),
                    members,
                    _option(fields, "generate") is not None,
                    _option(fields, "instance"),
                )
        elif word == "SURFACE":
            record = Surface(
                _option(fields, "name", ""),
                _option(fields, "type", "ELEMENT").upper(),
                [
                    SurfaceEntry(
                        row[0],
                        row[1] if len(row) > 1 else "",
                        _float(row[2]) if len(row) > 2 and row[2] else None,
                    )
                    for row in rows
                ],
            )
        elif word == "SOLID SECTION":
            record = SolidSection(
                _option(fields, "elset", ""),
                _option(fields, "material", ""),
                _float(rows[0][0]) if rows and rows[0][0] else None,
            )
        elif word == "PART":
            record = PartDefinition(_option(fields, "name", "Part"))
        elif word == "MATERIAL":
            record = MaterialDefinition(_option(fields, "name", "Material"))
        elif word == "ASSEMBLY":
            record = AssemblyDefinition(_option(fields, "name", "Assembly"))
        elif word == "STEP":
            record = StepDefinition(
                _option(fields, "name", "Step"),
                _option(fields, "nlgeom", "NO").upper() == "YES",
                int(_option(fields, "inc", "100")),
            )
        elif (
            word == "ELASTIC"
            and len(rows) == 1
            and len(rows[0]) == 2
            and _option(fields, "type", "ISOTROPIC").upper() == "ISOTROPIC"
        ):
            record = Elastic(_float(rows[0][0]), _float(rows[0][1]))
        elif word == "HYPERELASTIC":
            model: str = next(
                token.strip().upper()
                for token in fields[1:]
                if "=" not in token and token.strip()
            )
            record = Hyperelastic(
                model,
                int(_option(fields, "n", "1")),
                [_float(v) for row in rows for v in row if v],
            )
        elif word == "DENSITY" and len(rows) == 1:
            record = Density(_float(rows[0][0]))
        elif word == "INSTANCE":
            translation: tuple[float, ...] | None
            rotation: tuple[float, ...] | None
            translation, rotation = None, None
            if rows and len(rows[0]) == 3:
                translation = tuple(map(_float, rows.pop(0)))
            if rows:
                if len(rows) != 1 or len(rows[0]) != 7:
                    raise ValueError("Unsupported instance definition.")
                rotation = tuple(map(_float, rows[0]))
            record = Instance(
                _option(fields, "name", ""),
                _option(fields, "part", ""),
                translation,
                rotation,
            )
        elif word == "STATIC" and rows:
            values = [_float(v) if v else None for v in rows[0]]
            values += [None] * (4 - len(values))
            record = Static(
                values[0] if values[0] is not None else 0.1,
                values[1] or 1.0,
                values[2],
                values[3],
            )
        elif word == "BOUNDARY":
            record = Boundary(
                [
                    BoundaryValue(
                        row[0],
                        int(row[1]),
                        int(row[2]) if len(row) > 2 and row[2] else int(row[1]),
                        _float(row[3]) if len(row) > 3 and row[3] else 0.0,
                    )
                    for row in rows
                ]
            )
        elif word == "CLOAD":
            record = ConcentratedLoad(
                [NodalForce(row[0], int(row[1]), _float(row[2])) for row in rows]
            )
        elif word in {"DLOAD", "DSLOAD"}:
            values = [DistributedForce(row[0], row[1], _float(row[2])) for row in rows]
            record = DistributedLoad(values) if word == "DLOAD" else SurfaceLoad(values)
        elif word == "COUPLING":
            record = Coupling(
                _option(fields, "constraint name", ""),
                _option(fields, "ref node", ""),
                _option(fields, "surface", ""),
            )
        elif word == "KINEMATIC" and rows:
            record = Kinematic(
                int(rows[0][0]),
                int(rows[0][1]) if len(rows[0]) > 1 else int(rows[0][0]),
            )
        elif (
            word == "SPRING" and len(rows) == 1 and _option(fields, "nonlinear") is None
        ):
            # Blank DOF row for SPRINGA is not present in the nonblank rows.
            record = Spring(_option(fields, "elset", ""), _float(rows[0][0]))
        elif (
            word == "SPRING" and len(rows) == 2 and _option(fields, "nonlinear") is None
        ):
            record = Spring(
                _option(fields, "elset", ""),
                _float(rows[1][0]),
                int(rows[0][0]),
                int(rows[0][1]) if len(rows[0]) > 1 and rows[0][1] else None,
            )
        elif word == "CONNECTOR SECTION" and rows:
            record = ConnectorSection(
                _option(fields, "elset", ""),
                ", ".join(rows[0]),
                rows[1][0] if len(rows) > 1 else None,
                rows[1][1] if len(rows) > 1 and len(rows[1]) > 1 else None,
            )
        elif (
            word == "ORIENTATION"
            and rows
            and len(rows[0]) == 6
            and _option(fields, "system", "RECTANGULAR").upper() == "RECTANGULAR"
        ):
            record = Orientation(
                _option(fields, "name", ""),
                tuple(map(_float, rows[0][:3])),
                tuple(map(_float, rows[0][3:6])),
                int(rows[1][0]) if len(rows) > 1 and rows[1][0] else 1,
                _float(rows[1][1])
                if len(rows) > 1 and len(rows[1]) > 1 and rows[1][1]
                else 0.0,
            )
        elif word == "MPC":
            record = MultiPointConstraint([MpcValue(row[0], row[1:]) for row in rows])
        elif word == "OUTPUT":
            frequency: str | None = _option(fields, "frequency")
            record = Output(
                "HISTORY" if _option(fields, "history") is not None else "FIELD",
                int(frequency) if frequency is not None else None,
            )
        elif word == "NODE OUTPUT":
            record = NodeOutput(
                [v for row in rows for v in row if v], _option(fields, "nset")
            )
        elif word == "ELEMENT OUTPUT":
            record = ElementOutput(
                [v for row in rows for v in row if v], _option(fields, "elset")
            )
        elif word == "SURFACE INTERACTION":
            record = SurfaceInteraction(_option(fields, "name", ""))
        elif word == "SURFACE BEHAVIOR" and not rows:
            record = SurfaceBehavior(_option(fields, "pressure-overclosure", "HARD"))
        elif word == "CONTACT":
            record = GeneralContact()
        elif word == "CONTACT INCLUSIONS":
            record = ContactInclusions(
                [ContactPair(row[0], row[1] if len(row) > 1 else "") for row in rows]
            )
        elif word == "CONTACT PROPERTY ASSIGNMENT" and all(
            len(row) == 3 for row in rows
        ):
            record = ContactPropertyAssignment([ContactProperty(*row) for row in rows])
        else:
            return RawRecord(word, header + "".join(data))
        record.bind_source(header, data)
        return record
    except (ValueError, IndexError, TypeError, OverflowError, StopIteration):
        return RawRecord(word, header + "".join(data))


@dataclass(slots=True)
class Parts:
    """
    Collect geometry, named regions and section assignments for an INP part.

    Attributes:
        name: Name used for registration or lookup.
        node_blocks: Coordinate records in source order.
        elements: Element definitions grouped by their input blocks.
        node_sets: Nodal sets indexed by their INP names.
        element_sets: Element sets indexed by their INP names.
        surfaces: Named collections of oriented element faces.
        sections: Section definitions that assign materials to element sets.
    """

    name: str = ""
    node_blocks: list[Nodes] = field(default_factory=list)
    elements: list[Elements] = field(default_factory=list)
    node_sets: list[NodeSet] = field(default_factory=list)
    element_sets: list[ElementSet] = field(default_factory=list)
    surfaces: list[Surface] = field(default_factory=list)
    sections: list[SolidSection] = field(default_factory=list)

    @property
    def nodes(self) -> np.ndarray:
        """
        Nodes.

        Returns:
            Nodes.
        """
        return (
            np.concatenate(
                [
                    np.column_stack((block.labels - 1, block.coordinates))
                    for block in self.node_blocks
                ]
            )
            if self.node_blocks
            else np.empty((0, 4))
        )

    def node_set_labels(self, name: str) -> np.ndarray:
        """
        Resolve a named node set to its original Abaqus labels.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Node set labels.
        """
        return self._set_labels(name, self.node_sets)

    def element_set_labels(self, name: str) -> np.ndarray:
        """
        Resolve a named element set to its original Abaqus labels.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Element set labels.
        """
        return self._set_labels(name, self.element_sets)

    @staticmethod
    def _set_labels(
        name: str, sets: list[NodeSet], visiting: tuple[str, ...] = ()
    ) -> np.ndarray:
        """
        Resolve nested INP sets to their numeric member labels.

        Args:
            name: Name used for registration or lookup.
            sets: Named sets available while resolving references.
            visiting: Sets in the current recursion path, used to detect cycles.

        Returns:
            Set labels.
        """
        if name in visiting:
            raise ValueError(f"Cyclic set reference: {name}")
        members: list[Any] = []
        for block in sets:
            if block.name != name:
                continue
            if block.generate:
                members.extend(block.numeric_labels())
            else:
                for member in block.members:
                    if member.isdigit():
                        members.append(int(member))
                    else:
                        members.extend(
                            Parts._set_labels(member, sets, (*visiting, name))
                        )
        return np.unique(np.asarray(members, dtype=np.int64))


@dataclass(slots=True)
class Materials:
    """
    Group constitutive properties under an INP material name.

    Attributes:
        name: Name used for registration or lookup.
        elastic: Elastic material property record, if present.
        hyperelastic: Hyperelastic material property record, if present.
        density: Mass per unit reference volume.
    """

    name: str = ""
    elastic: Elastic | None = None
    hyperelastic: Hyperelastic | None = None
    density: Density | None = None


@dataclass(slots=True)
class Assembly:
    """
    Group placed instances, sets and constraints in an Abaqus assembly.

    Attributes:
        name: Name used for registration or lookup.
        instances: Placed instances indexed by assembly name.
        node_blocks: Coordinate records in source order.
        node_sets: Nodal sets indexed by their INP names.
        element_sets: Element sets indexed by their INP names.
        surfaces: Named collections of oriented element faces.
    """

    name: str = "Assembly"
    instances: list[Instance] = field(default_factory=list)
    node_blocks: list[Nodes] = field(default_factory=list)
    node_sets: list[NodeSet] = field(default_factory=list)
    element_sets: list[ElementSet] = field(default_factory=list)
    surfaces: list[Surface] = field(default_factory=list)

    def read(self, origin_data: list[str], ind: int) -> None:
        """
        Read.

        Args:
            origin_data: Source lines to read from the input deck.
            ind: Index of the reference-coordinate derivative.
        """
        text: str = "".join(
            line if line.endswith(("\n", "\r")) else line + "\n"
            for line in origin_data[ind:]
        )
        model: FEA_INP = FEA_INP.from_text(text)
        self.name = model.assemble.name
        self.instances = model.assemble.instances
        self.node_blocks = model.assemble.node_blocks
        self.node_sets = model.assemble.node_sets
        self.element_sets = model.assemble.element_sets
        self.surfaces = model.assemble.surfaces

    def write_inp(self, stream: TextIO) -> None:
        """
        Write the current INP records in deck order.

        Args:
            stream: Open text stream receiving the rendered input deck.
        """
        model: FEA_INP = FEA_INP()
        model.records.append(AssemblyDefinition(self.name))
        for instance in self.instances:
            model.records.extend(
                [instance, RawRecord("END INSTANCE", "*End Instance\n")]
            )
        model.records.extend(self.node_blocks)
        model.records.extend(self.node_sets)
        model.records.extend(self.element_sets)
        model.records.extend(self.surfaces)
        model.records.append(RawRecord("END ASSEMBLY", "*End Assembly\n"))
        stream.write(model.to_text())


@dataclass(slots=True)
class Steps:
    """
    Collect analysis settings, boundary conditions, loads and output requests for a step.

    Attributes:
        name: Name used for registration or lookup.
        definition: Specification used by the input keyword.
        static: Static procedure settings for the analysis step.
        boundaries: Boundary records active during this step.
        concentrated_loads: Concentrated-load records defined for the step.
        distributed_loads: Distributed-load records defined for the step.
        surface_loads: Loads applied to named surfaces during this step.
        outputs: Output requests attached to this step.
        node_outputs: Nodal field requests associated with this step.
        element_outputs: Element field requests associated with this step.
        other_records: Additional records retained for round-trip writing.
    """

    name: str = ""
    definition: StepDefinition | None = None
    static: Static | None = None
    boundaries: list[Boundary] = field(default_factory=list)
    concentrated_loads: list[ConcentratedLoad] = field(default_factory=list)
    distributed_loads: list[DistributedLoad] = field(default_factory=list)
    surface_loads: list[SurfaceLoad] = field(default_factory=list)
    outputs: list[Output] = field(default_factory=list)
    node_outputs: list[NodeOutput] = field(default_factory=list)
    element_outputs: list[ElementOutput] = field(default_factory=list)
    other_records: list[InpRecord] = field(default_factory=list)


class FEA_INP:
    """
    Read, edit and write an ordered sequence of Abaqus input records.

    Attributes:
        __slots__: Slots.
        Parts: Class used for named part definitions.
        Materials: Class used to group material property records.
        Assembly: Class used to construct the assembly view of an input deck.
        Steps: Class used to group the records belonging to an analysis step.
        part: Part definition providing local geometry and element blocks.
        material: Constitutive material assigned to the element region.
        assemble: Assembly definition parsed from the input deck.
        steps: Analysis steps in input-deck order.
        mesh: Geometry and element definitions of the model.
        records: Input records in their original order.
        preamble: Text preceding the first INP keyword.
        source_path: Path of the source input deck.
    """

    __slots__: tuple[str, str, str, str, str, str, str, str] = (
        "assemble",
        "material",
        "mesh",
        "part",
        "preamble",
        "records",
        "source_path",
        "steps",
    )
    Parts: type[Parts] = Parts
    Materials: type[Materials] = Materials
    Assembly: type[Assembly] = Assembly
    Steps: type[Steps] = Steps

    def __init__(self) -> None:
        """Initialize FEA INP with the supplied configuration."""
        self.part: list[Parts] = []
        self.material: list[Materials] = []
        self.assemble: Assembly = Assembly()
        self.steps: list[Steps] = []
        self.mesh: Parts = Parts("Global")
        self.records: list[InpRecord] = []
        self.preamble: str = ""
        self.source_path: Path | None = None

    @classmethod
    def from_text(cls, text: str) -> FEA_INP:
        """
        Construct an input model from an INP string.

        Args:
            text: Source text to parse or preserve.

        Returns:
            Input model from an INP string.
        """
        model: Self = cls()
        model.read_text(text)
        return model

    def read_text(self, text: str) -> None:
        """
        Parse an input deck and rebuild its typed model views.

        Args:
            text: Source text to parse or preserve.
        """
        raw: bytes = text.encode("utf-8", errors="surrogateescape")
        count: ct.c_size_t = ct.c_size_t()
        check(lib.torchfea_inp_records(raw, len(raw), None, 0, ct.byref(count)))
        offsets: ct.Array[ct.c_size_t] = (ct.c_size_t * (3 * count.value))()
        check(
            lib.torchfea_inp_records(
                raw, len(raw), offsets, len(offsets), ct.byref(count)
            )
        )

        def decode(data: bytes) -> str:
            """
            Decode INP bytes while retaining undecodable source characters.

            Args:
                data: Data to parse or restore in the current record.

            Returns:
                Text corresponding to the requested decode.
            """
            return data.decode("utf-8", errors="surrogateescape")

        self.preamble = decode(raw[: offsets[0]]) if count.value else text
        self.records = []
        for start, middle, end in zip(offsets[::3], offsets[1::3], offsets[2::3]):
            header: str = decode(raw[start:middle])
            lines: list[str] = decode(raw[middle:end]).splitlines(keepends=True)
            self.records.append(_parse_record(header, lines))
        self.refresh_views()

    def append_line(self, line: str) -> None:
        """
        Internal incremental construction; promoted to fixed record classes on refresh.

        Args:
            line: One line of the input deck.
        """
        if line.lstrip().startswith("*") and not line.lstrip().startswith("**"):
            self.records.append(
                RawRecord(line.lstrip()[1:].split(",", 1)[0].strip().upper(), line)
            )
        elif self.records:
            last: InpRecord = self.records[-1]
            if not isinstance(last, RawRecord):
                if line.lstrip().startswith("**"):
                    self.records.append(RawRecord("COMMENT", line))
                else:
                    raise TypeError("Data lines must follow a keyword record.")
            else:
                last.text += line
        else:
            self.preamble += line

    def refresh_views(self) -> None:
        """Rebuild the part, material, assembly and step views from the records."""
        promoted: list[Any] = []
        for record in self.records:
            if isinstance(record, RawRecord):
                if record.keyword_name == "COMMENT":
                    promoted.append(record)
                    continue
                lines: list[str] = record.text.splitlines(keepends=True)
                header: str = lines.pop(0)
                while (
                    header.rstrip().endswith(",")
                    and lines
                    and lines[0].lstrip()[:1].isalpha()
                ):
                    header += lines.pop(0)
                record: InpRecord = _parse_record(header, lines)
            promoted.append(record)
        self.records = promoted
        self.part, self.material, self.steps = [], [], []
        self.assemble = Assembly()
        self.mesh = Parts("Global")
        part: Parts | None = None
        material: Materials | None = None
        step: Steps | None = None
        in_assembly: bool = False
        for record in self.records:
            if isinstance(record, PartDefinition):
                part = Parts(record.name)
                self.part.append(part)
                material = None
            elif record.keyword == "END PART":
                part = None
            elif isinstance(record, AssemblyDefinition):
                self.assemble.name = record.name
                in_assembly = True
                material = None
            elif record.keyword == "END ASSEMBLY":
                in_assembly = False
            elif isinstance(record, MaterialDefinition):
                material = Materials(record.name)
                self.material.append(material)
            elif isinstance(record, StepDefinition):
                step = Steps(record.name, record)
                self.steps.append(step)
                material = None
            elif record.keyword == "END STEP":
                step = None
            elif isinstance(record, Elastic) and material is not None:
                material.elastic = record
            elif isinstance(record, Hyperelastic) and material is not None:
                material.hyperelastic = record
            elif isinstance(record, Density) and material is not None:
                material.density = record
            elif isinstance(record, Instance):
                self.assemble.instances.append(record)
            elif step is not None:
                if isinstance(record, Static):
                    step.static = record
                elif isinstance(record, Boundary):
                    step.boundaries.append(record)
                elif isinstance(record, ConcentratedLoad):
                    step.concentrated_loads.append(record)
                elif isinstance(record, SurfaceLoad):
                    step.surface_loads.append(record)
                elif isinstance(record, DistributedLoad):
                    step.distributed_loads.append(record)
                elif isinstance(record, Output):
                    step.outputs.append(record)
                elif isinstance(record, NodeOutput):
                    step.node_outputs.append(record)
                elif isinstance(record, ElementOutput):
                    step.element_outputs.append(record)
                else:
                    step.other_records.append(record)
            else:
                target: Parts = part if part is not None else self.mesh
                if isinstance(record, Nodes):
                    target.node_blocks.append(record)
                    if in_assembly:
                        self.assemble.node_blocks.append(record)
                elif isinstance(record, Elements):
                    target.elements.append(record)
                elif isinstance(record, ElementSet):
                    target.element_sets.append(record)
                    if in_assembly:
                        self.assemble.element_sets.append(record)
                elif isinstance(record, NodeSet):
                    target.node_sets.append(record)
                    if in_assembly:
                        self.assemble.node_sets.append(record)
                elif isinstance(record, Surface):
                    target.surfaces.append(record)
                    if in_assembly:
                        self.assemble.surfaces.append(record)
                elif isinstance(record, SolidSection):
                    target.sections.append(record)
        # Inline sets on *NODE and *ELEMENT are visible as typed set records.
        for target in [*self.part, self.mesh]:
            for block in target.node_blocks:
                if block.node_set:
                    target.node_sets.append(
                        NodeSet(block.node_set, list(map(str, block.labels)))
                    )
            for block in target.elements:
                if block.element_set:
                    target.element_sets.append(
                        ElementSet(block.element_set, list(map(str, block.labels)))
                    )

    def find(self, keyword: str) -> list[InpRecord]:
        """
        Collect records matching the requested Abaqus keyword.

        Args:
            keyword: Abaqus keyword used in the record header.

        Returns:
            Find.
        """
        return [record for record in self.records if record.keyword == keyword.upper()]

    def to_text(self) -> str:
        """
        Render the record as INP text, preserving original lines when possible.

        Returns:
            Text corresponding to the requested to text.
        """
        return self.preamble + "".join(record.to_text() for record in self.records)

    def read_inp(self, path: str | Path) -> None:
        """
        Read an Abaqus input deck from disk.

        Args:
            path: Filesystem path to the input or output file.
        """
        path = Path(path)
        self.read_text(path.read_bytes().decode("utf-8", errors="surrogateescape"))
        self.source_path = path.resolve()

    def write_inp(self, path: str | Path) -> None:
        """
        Write the current INP records in deck order.

        Args:
            path: Filesystem path to the input or output file.
        """
        Path(path).write_bytes(self.to_text().encode("utf-8", errors="surrogateescape"))

    @classmethod
    def from_controller(
        cls,
        controller: FEAController,
        *,
        nlgeom: bool = True,
        initial_increment: float = 0.1,
        minimum_increment: float = 1e-6,
        maximum_increment: float = 0.1,
        maximum_increments: int = 1000,
        native_interactions: bool = False,
    ) -> FEA_INP:
        """
        Reconstruct an input description from the controller's archived definition.

        Args:
            controller: Controller owning the assembly and solver configuration.
            nlgeom: Whether geometric nonlinearity is enabled for the step.
            initial_increment: Load-factor increment attempted at the first
                continuation step.
            minimum_increment: Smallest permitted load-factor increment after
                cutback.
            maximum_increment: Largest permitted load-factor increment.
            maximum_increments: Upper bound on the number of step increments.
            native_interactions: Native interaction options preserved in the input record.

        Returns:
            From controller.
        """
        from .converters import controller_to_inp

        return controller_to_inp(
            controller,
            nlgeom=nlgeom,
            initial_increment=initial_increment,
            minimum_increment=minimum_increment,
            maximum_increment=maximum_increment,
            maximum_increments=maximum_increments,
            native_interactions=native_interactions,
        )
