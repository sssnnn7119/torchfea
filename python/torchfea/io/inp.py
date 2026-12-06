"""Typed Abaqus INP models with lossless read/write for unedited records.

Known entities have fixed dataclass fields. Unknown keywords use RawRecord
with an explicit text field so round trips retain all input without pretending
that the finite-element solver implements every Abaqus keyword.
"""

from __future__ import annotations

import ctypes as ct
import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np

from .._native import ModelHandle, check, cpu_tensors, lib

if TYPE_CHECKING:
    from typing import Any, Self

    from ..controller import FEAController
    from ..model import Part
    from ..model.elements.base import BaseElement


def _encode_fields(values: list[Any]) -> bytes:
    """Encode editable record fields for the C interface.

    Args:
        values: Numerical tables, options and source strings.

    Returns:
        UTF-8 JSON with exceptional scalar values represented explicitly.
    """
    return json.dumps(_inp_fields(values), ensure_ascii=False, allow_nan=False).encode()


def _document_result(function: Any, raw: bytes, *args: int) -> Any:
    """Decode an owned response and release it through the native allocator.

    Args:
        function: Native document entry point.
        raw: Bytes of the source or record descriptor.
        *args: Additional arguments for the entry point.

    Returns:
        Decoded document fields.
    """
    data: ct.c_void_p = ct.c_void_p()
    length: ct.c_size_t = ct.c_size_t()
    check(function(raw, len(raw), *args, ct.byref(data), ct.byref(length)))
    try:
        return json.loads(
            ct.string_at(data, length.value).decode("utf-8", "surrogateescape")
        )
    finally:
        lib.torchfea_library_free_bytes(data)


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

    def _native_fields(self, mode: int) -> Any:
        """Forward this record's editable fields and source metadata to the native writer.

        Args:
            mode: Header fields, data lines, canonical or source-preserving rendering.

        Returns:
            Native writer output for the requested mode.
        """
        values: list[Any] = [
            self.keyword,
            self,
            self._source_header,
            self.known_parameters,
        ]
        if mode == 3:
            values.extend((self._original_render, self._source_data))
        return _document_result(
            lib.torchfea_inp_format_record, _encode_fields(values), mode
        )

    def header_values(self) -> list[tuple[str, str | None]]:
        """
        List the keyword options to write in this record's INP header.

        Returns:
            Ordered option names and values. A missing value represents a flag.
        """
        return [tuple(pair) for pair in self._native_fields(0)]

    def data_lines(self) -> list[str]:
        """
        Format the INP data lines that follow this keyword.

        Returns:
            Formatted data lines, without line endings.
        """
        return self._native_fields(1)

    def bind_source(self, header: str, data: list[str]) -> None:
        """
        Retain the source lines so an unedited record round-trips verbatim.

        Args:
            header: INP keyword line and its options.
            data: Data to parse or restore in the current record.
        """
        self._source_header = header
        self._source_data = list(data)
        self._original_render = self._native_fields(2)

    def to_text(self) -> str:
        """
        Render the record as INP text, preserving original lines when possible.

        Returns:
            Text corresponding to the requested to text.
        """
        return self._native_fields(3)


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

    def numeric_labels(self) -> np.ndarray:
        """
        Expand the set specification into numeric INP labels.

        Returns:
            Numeric labels.
        """
        return _set_members(self.name, [self], True)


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

    def transform_matrix(self) -> np.ndarray:
        """
        Compose the instance rotation and translation into a placement matrix.

        Returns:
            Transform matrix.
        """
        translation: np.ndarray | None = (
            None
            if self.translation is None
            else np.ascontiguousarray(self.translation, dtype=np.float64).reshape(3)
        )
        rotation: np.ndarray | None = (
            None
            if self.rotation is None
            else np.ascontiguousarray(self.rotation, dtype=np.float64).reshape(7)
        )
        matrix: np.ndarray = np.empty((4, 4), dtype=np.float64)
        check(
            lib.torchfea_inp_placement(
                None if translation is None else translation.ctypes.data,
                None if rotation is None else rotation.ctypes.data,
                matrix.ctypes.data,
            )
        )
        return matrix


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


def _set_members(name: str, sets: list[NodeSet], numeric: bool) -> np.ndarray:
    """Bind set definitions to the native label resolver.

    Args:
        name: Requested set name.
        sets: Node or element set definitions in deck order.
        numeric: Interpret every member as a number for an individual block.

    Returns:
        Sorted original INP labels.
    """
    request: bytes = json.dumps(
        [name, [[block.name, block.members, block.generate] for block in sets], numeric]
    ).encode()
    try:
        values: list[int] = _document_result(lib.torchfea_inp_set_labels, request)
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    return np.asarray(values, dtype=np.int64)


_RECORD_TYPES: dict[str, type[InpRecord]] = {
    cls.__name__: cls
    for cls in (
        Nodes,
        Elements,
        NodeSet,
        ElementSet,
        Surface,
        SolidSection,
        PartDefinition,
        MaterialDefinition,
        AssemblyDefinition,
        StepDefinition,
        Elastic,
        Hyperelastic,
        Density,
        Instance,
        Static,
        Boundary,
        ConcentratedLoad,
        DistributedLoad,
        SurfaceLoad,
        Coupling,
        Kinematic,
        Spring,
        ConnectorSection,
        Orientation,
        MultiPointConstraint,
        Output,
        NodeOutput,
        ElementOutput,
        SurfaceInteraction,
        SurfaceBehavior,
        GeneralContact,
        ContactInclusions,
        ContactPropertyAssignment,
    )
}
"""Python record views returned for each native record type."""

_ROW_TYPES: dict[str, type] = {
    "Surface": SurfaceEntry,
    "Boundary": BoundaryValue,
    "ConcentratedLoad": NodalForce,
    "DistributedLoad": DistributedForce,
    "SurfaceLoad": DistributedForce,
    "MultiPointConstraint": MpcValue,
    "ContactInclusions": ContactPair,
    "ContactPropertyAssignment": ContactProperty,
}
"""Python dataclasses for nested record rows."""


def _read_records(raw: bytes) -> tuple[str, list[InpRecord]]:
    """Wrap the native records and retain their original source bytes for editable views.

    Args:
        raw: INP document bytes, including comments and original line endings.

    Returns:
        Source preamble and typed records in file order.
    """
    records: list[list[Any]] = _document_result(lib.torchfea_inp_parse_document, raw)
    result: list[InpRecord] = []
    for start, middle, end, keyword, name, args in records:
        header: str = raw[start:middle].decode("utf-8", "surrogateescape")
        body: str = raw[middle:end].decode("utf-8", "surrogateescape")
        if name == "RawRecord":
            result.append(RawRecord(keyword, header + body))
            continue
        if name == "Nodes":
            args[0], args[1] = (
                np.asarray(args[0], dtype=np.int64),
                np.asarray(args[1], dtype=float),
            )
        elif name == "Elements":
            args[1], args[2] = (
                np.asarray(args[1], dtype=np.int64),
                np.asarray(args[2], dtype=np.int64),
            )
        elif name in _ROW_TYPES:
            args[-1] = [_ROW_TYPES[name](*row) for row in args[-1]]
        elif name == "Instance":
            args[2:] = [
                tuple(value) if value is not None else None for value in args[2:]
            ]
        elif name == "Orientation":
            args[1:3] = [tuple(value) for value in args[1:3]]
        record: InpRecord = _RECORD_TYPES[name](*args)
        record.bind_source(header, body.splitlines(keepends=True))
        result.append(record)
    first: int = records[0][0] if records else len(raw)
    return raw[:first].decode("utf-8", "surrogateescape"), result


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
        rows = [
            np.column_stack((b.labels - 1, b.coordinates)) for b in self.node_blocks
        ]
        return np.concatenate(rows) if rows else np.empty((0, 4))

    def node_set_labels(self, name: str) -> np.ndarray:
        """
        Resolve a named node set to its original Abaqus labels.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Node set labels.
        """
        return _set_members(name, self.node_sets, False)

    def element_set_labels(self, name: str) -> np.ndarray:
        """
        Resolve a named element set to its original Abaqus labels.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Element set labels.
        """
        return _set_members(name, self.element_sets, False)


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

    __slots__ = (
        "assemble",
        "material",
        "mesh",
        "part",
        "preamble",
        "records",
        "source_path",
        "steps",
    )
    assemble: Assembly
    material: list[Materials]
    mesh: Parts
    part: list[Parts]
    preamble: str
    records: list[InpRecord]
    source_path: Path | None
    steps: list[Steps]
    Parts: type[Parts] = Parts
    Materials: type[Materials] = Materials
    Assembly: type[Assembly] = Assembly
    Steps: type[Steps] = Steps

    def __init__(self) -> None:
        """Initialize FEA INP with the supplied configuration."""
        self.part = []
        self.material = []
        self.assemble = Assembly()
        self.steps = []
        self.mesh = Parts("Global")
        self.records = []
        self.preamble = ""
        self.source_path = None

    @classmethod
    def from_text(cls, text: str) -> Self:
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
        self.preamble, self.records = _read_records(
            text.encode("utf-8", "surrogateescape")
        )
        self._rebuild_views()

    def append_line(self, line: str) -> None:
        """
        Internal incremental construction; promoted to fixed record classes on refresh.

        Args:
            line: One line of the input deck.
        """
        kind, keyword = _document_result(
            lib.torchfea_inp_classify_line, line.encode("utf-8", "surrogateescape")
        )
        if kind == "keyword":
            self.records.append(RawRecord(keyword, line))
        elif not self.records:
            self.preamble += line
        elif isinstance(self.records[-1], RawRecord):
            self.records[-1].text += line
        elif kind == "comment":
            self.records.append(RawRecord("COMMENT", line))
        else:
            raise TypeError("Data lines must follow a keyword record.")

    def refresh_views(self) -> None:
        """Rebuild the part, material, assembly and step views from the records."""
        records = []
        for r in self.records:
            if isinstance(r, RawRecord) and r.keyword_name != "COMMENT":
                parsed = _read_records(r.text.encode("utf-8", "surrogateescape"))[1]
                if parsed:
                    records.extend(parsed)
                    continue
            records.append(r)
        self.records = records
        self._rebuild_views()

    def _rebuild_views(self) -> None:
        """Attach the ordered record objects to their part, material, assembly and step views."""
        descriptors: list[list[Any]] = [
            [
                type(r).__name__,
                r.keyword,
                bool(getattr(r, "node_set", None) or getattr(r, "element_set", None)),
            ]
            for r in self.records
        ]
        groups: list[list[Any]] = _document_result(
            lib.torchfea_inp_views, json.dumps(descriptors).encode()
        )
        self.part, self.material, self.steps = [], [], []
        for kind, owner, singles, collections in groups:
            name: str = self.records[owner].name if owner >= 0 else ""
            view: Parts | Materials | Steps | Assembly
            if kind == "part":
                view = Parts(name)
                self.part.append(view)
            elif kind == "material":
                view = Materials(name)
                self.material.append(view)
            elif kind == "step":
                view = Steps(name, self.records[owner])
                self.steps.append(view)
            elif kind == "assembly":
                self.assemble = view = Assembly()
                if owner >= 0:
                    view.name = name
            else:
                self.mesh = view = Parts("Global")
            for attr, index in singles.items():
                setattr(view, attr, self.records[index])
            for attr, indices in collections.items():
                if attr not in ("inline_nodes", "inline_elements"):
                    setattr(view, attr, [self.records[i] for i in indices])
            for index in collections.get("inline_nodes", []):
                block: Nodes = self.records[index]
                view.node_sets.append(
                    NodeSet(block.node_set, list(map(str, block.labels)))
                )
            for index in collections.get("inline_elements", []):
                element: Elements = self.records[index]
                view.element_sets.append(
                    ElementSet(element.element_set, list(map(str, element.labels)))
                )

    def find(self, keyword: str) -> list[InpRecord]:
        """
        Collect records matching the requested Abaqus keyword.

        Args:
            keyword: Abaqus keyword used in the record header.

        Returns:
            Find.
        """
        return [r for r in self.records if r.keyword == keyword.upper()]

    def to_text(self) -> str:
        """
        Render the record as INP text, preserving original lines when possible.

        Returns:
            Text corresponding to the requested to text.
        """
        return self.preamble + "".join(r.to_text() for r in self.records)

    def read_inp(self, path: str | Path) -> None:
        """
        Read an Abaqus input deck from disk.

        Args:
            path: Filesystem path to the input or output file.
        """
        path = Path(path)
        self.preamble, self.records = _read_records(path.read_bytes())
        self._rebuild_views()
        self.source_path = path.resolve()

    def write_inp(self, path: str | Path) -> None:
        """
        Write the current INP records in deck order.

        Args:
            path: Filesystem path to the input or output file.
        """
        Path(path).write_bytes(self.to_text().encode("utf-8", errors="surrogateescape"))

    @classmethod
    def from_part(cls, part: Part, part_name: str = "Part-1") -> Self:
        """Create an INP mesh document from a part's geometry and sets.

        Args:
            part: Part supplying nodes, connectivity, sets and surfaces.
            part_name: Name to use in the exported part record.

        Returns:
            Document containing the exported mesh.
        """
        return cls.from_text(cls._part_text(part, part_name))

    @classmethod
    def write_part(
        cls, part: Part, path: str | Path, part_name: str = "Part-1"
    ) -> None:
        """Write a part's geometry and sets directly to an INP file."""
        Path(path).write_bytes(
            cls._part_text(part, part_name).encode("utf-8", "surrogateescape")
        )

    @staticmethod
    def _part_text(part: Part, part_name: str) -> str:
        """Encode live part geometry using the native INP mesh writer."""
        blocks = [
            [type(block).__name__, block._elems_index.tolist(), block._elems.tolist()]
            for block in part.elems.values()
        ]
        surfaces = [
            [
                name,
                [(ids.reshape(-1).tolist(), side) for ids, side in part.surfaces[name]],
            ]
            for name in part.surfaces
        ]
        fields = [
            part_name,
            part.nodes.tolist(),
            blocks,
            list(part.set_nodes.items()),
            list(part.set_elements.items()),
            surfaces,
        ]
        return _document_result(lib.torchfea_inp_export_part, _encode_fields(fields))

    @staticmethod
    def _read_model(path: str | os.PathLike[str]) -> ModelHandle:
        """Open a native model directly from a solid-element input deck."""
        return ModelHandle(lib.torchfea_model_read_inp, os.fsencode(path))

    @cpu_tensors()
    def to_controller(self, create_instance: bool = True) -> FEAController:
        """Import the document's supported solid parts as an editable model.

        Args:
            create_instance: Place one instance of each imported part.

        Returns:
            Controller with an editable assembly and a static solver.
        """
        from ..controller import FEAController
        from ..model import Assembly, Instance
        from ..solver import StaticImplicitSolver

        controller = FEAController()
        controller.assembly = Assembly()
        source = self.to_text().encode("utf-8", "surrogateescape")
        for name, part in _editable_parts(source).items():
            controller.assembly.add_part(part, name)
            if create_instance:
                controller.assembly.add_instance(Instance(name), name)
        controller.solver = StaticImplicitSolver()
        return controller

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
        """Retain the full job export entry point from the Python implementation."""
        raise NotImplementedError(
            "Exporting a complete controller to INP is unsupported."
        )


def from_inp(inp: FEA_INP, create_instance: bool = True) -> FEAController:
    """Import an editable input deck as a TorchFEA model.

    Args:
        inp: Parsed or edited Abaqus input document.
        create_instance: Place one instance of each imported part.

    Returns:
        Controller with the imported parts.
    """
    return inp.to_controller(create_instance)


@cpu_tensors()
def _editable_parts(source: bytes) -> dict[str, Part]:
    """Wrap native part tables, keeping local indices and original element labels.

    Args:
        source: INP source bytes.

    Returns:
        Named editable parts owned by the caller.
    """
    import torch

    from ..model import Part, elements, materials

    tables: list[list[Any]] = _document_result(lib.torchfea_inp_editable_parts, source)
    parts: dict[str, Part] = {}
    for name, nodes, node_sets, element_sets, surfaces, blocks in tables:
        part: Part = Part(torch.tensor(nodes, dtype=torch.get_default_dtype()))
        for key, rows in node_sets.items():
            part.set_nodes[key] = np.asarray(rows, dtype=np.int64)
        for key, labels in element_sets.items():
            part.set_elements[key] = np.asarray(labels, dtype=np.int64)
        for cell_type, labels, connectivity, width, density, regions in blocks:
            block: BaseElement = elements.initialize_element(
                cell_type,
                torch.tensor(labels, dtype=torch.int64),
                torch.tensor(connectivity, dtype=torch.int64).reshape(-1, width),
            )
            for region, law, rows, first, second in regions:
                block.set_materials(
                    getattr(materials, law)(first, second),
                    name=region,
                    element_indices=np.asarray(rows, dtype=np.int64),
                )
            block.density = np.asarray(density, dtype=float)
            part.add_element(block, name=cell_type)
        for key, faces in surfaces.items():
            part.add_surface_set(
                key,
                [(np.asarray(labels, dtype=np.int64), side) for labels, side in faces],
            )
        parts[name] = part
    return parts


def _inp_fields(obj: Any, /) -> Any:
    """Project editable INP record fields.

    Args:
        obj: Python object whose fields are being visited.

    Returns:
        Portable fields in constructor order.
    """
    if isinstance(obj, str):
        try:
            obj.encode()
        except UnicodeEncodeError:
            return {"bytes": list(obj.encode("utf-8", "surrogateescape"))}
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"float": str(obj)}
    if isinstance(obj, np.ndarray):
        return _inp_fields(obj.tolist())
    if isinstance(obj, np.generic):
        return _inp_fields(obj.item())
    if isinstance(obj, (tuple, list)):
        return [_inp_fields(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _inp_fields(v) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj):
        return [
            _inp_fields(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.init
        ]
    if obj is None or isinstance(obj, (int, float, str)):
        return obj
    raise TypeError(f"Unsupported INP field {type(obj)!r}")
