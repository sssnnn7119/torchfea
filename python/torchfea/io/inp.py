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
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import wrap
from typing import TYPE_CHECKING, ClassVar, TextIO

import numpy as np
import torch

from .._native import ModelHandle, check, cpu_tensors, lib
from ..model import boundarys, constraints, loads
from ..model.elements import C3D4, C3D6, C3D8, C3D10, C3D15, C3D20, materials
from ..utils import Rotation

if TYPE_CHECKING:
    from typing import Any, Self

    from ..controller import FEAController
    from ..model import Assembly as ModelAssembly
    from ..model import Part
    from ..model.elements.base import BaseElement
    from ..model.elements.materials.base import Materials_Base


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
            create_instance: Place one instance of each imported part or flat solid mesh.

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
    @cpu_tensors()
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
    ) -> Self:
        """Build an independent Abaqus/Standard job from an editable model.

        Args:
            controller: Controller with the assembly and static solver to export.
            nlgeom: Enable Abaqus geometric nonlinearity.
            initial_increment: Initial fraction of the unit-duration static step.
            minimum_increment: Smallest permitted increment.
            maximum_increment: Largest permitted increment.
            maximum_increments: Maximum number of increments in the step.
            native_interactions: Allow ideal Abaqus connectors for penalty joints.

        Returns:
            Editable INP document with the placed mesh and supported analysis objects.
        """
        from ..solver import StaticImplicitSolver

        if controller.assembly is None:
            raise ValueError("The controller has no assembly.")
        if (
            controller.solver is not None
            and type(controller.solver) is not StaticImplicitSolver
        ):
            raise NotImplementedError("INP export supports static implicit analyses.")
        if not 0 < minimum_increment <= initial_increment <= maximum_increment <= 1:
            raise ValueError("Require 0 < minimum <= initial <= maximum increment <= 1.")
        if not isinstance(maximum_increments, int) or maximum_increments < 1:
            raise ValueError("maximum_increments must be a positive integer.")
        model = cls()
        deck = _ControllerToInp(model, controller.assembly, nlgeom, native_interactions)
        deck.write(
            "*Heading",
            "torchfea static analysis",
            "** Units are inherited from the model.",
            "** Instance transforms are included in the nodal coordinates.",
            "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
        )
        deck.mesh()
        deck.constraints()
        deck.boundary()
        deck.loads()
        deck.step(
            initial_increment, minimum_increment, maximum_increment, maximum_increments
        )
        for notice in sorted(deck.notices):
            warnings.warn(notice, UserWarning, stacklevel=2)
        model.refresh_views()
        return model


_EXPORT_SOLIDS = {C3D4, C3D6, C3D8, C3D10, C3D15, C3D20}


def _export_array(value: Any) -> np.ndarray:
    """Convert a model value to a finite CPU array."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if not np.isfinite(result).all():
        raise ValueError("Abaqus export requires finite numeric values.")
    return result


def _export_scalar(value: Any, description: str) -> float:
    """Read a uniform scalar from a prescribed model value."""
    array = _export_array(value)
    if array.size != 1:
        raise NotImplementedError(f"{description}: a uniform scalar is required.")
    return float(array.reshape(-1)[0])


class _ControllerToInp:
    """Map an editable assembly to one independent Abaqus static-job document."""

    def __init__(
        self,
        model: FEA_INP,
        assembly: ModelAssembly,
        nlgeom: bool,
        native_interactions: bool,
    ) -> None:
        """Collect the assembly registries and allocate export tables."""
        self.assembly = assembly
        self.nlgeom = nlgeom
        self.native_interactions = native_interactions
        self.model = model
        self.instances = assembly.get_instances()
        self.references = assembly.get_reference_points()
        self.next_node = 1
        self.next_element = 1
        self.name_count = 0
        self.node_ids: dict[str, np.ndarray] = {}
        self.element_ids: dict[str, dict[int, int]] = {}
        self.surfaces: dict[tuple[str, str], str] = {}
        self.rp_ids: dict[str, int] = {}
        self.fixed: dict[tuple[int, int], float] = {}
        self.cload: dict[tuple[int, int], float] = defaultdict(float)
        self.dload: dict[tuple[int, str], float] = defaultdict(float)
        self.dsload: dict[str, float] = defaultdict(float)
        self.material_records: list[InpRecord] = []
        self.notices: set[str] = set()
        self.coupled_nodes: set[int] = set()
        self.contact_pairs: set[tuple[str, str]] = set()

    def write(self, *lines: str) -> None:
        """Append raw lines for untyped job records."""
        for line in lines:
            self.model.append_line(line + "\n")

    def name(self, prefix: str) -> str:
        """Allocate a globally unique Abaqus set or object name."""
        self.name_count += 1
        return f"TF_{prefix}_{self.name_count}"

    def comment(self, text: str) -> None:
        """Append an ASCII comment describing an exported object."""
        text = text.replace("\n", " ").replace("\r", " ")
        text = text.encode("ascii", errors="backslashreplace").decode("ascii")
        self.write(*("** " + line for line in wrap(text, width=240)))

    def set(self, kind: str, ids: np.ndarray | list[int], name: str | None = None) -> str:
        """Append a named set of unique node or element labels."""
        ids = np.unique(np.asarray(ids, dtype=np.int64).reshape(-1))
        if not ids.size:
            raise ValueError(f"Cannot export an empty {kind}.")
        name = self.name(kind) if name is None else name
        members = list(map(str, ids))
        if kind.lower() == "nset":
            self.model.records.append(NodeSet(name, members))
        elif kind.lower() == "elset":
            self.model.records.append(ElementSet(name, members))
        else:
            raise ValueError(f"Unsupported set type '{kind}'.")
        return name

    def add_node(self, point: Any) -> int:
        """Append an auxiliary node and return its Abaqus label."""
        point = _export_array(point).reshape(-1)
        if point.size != 3:
            raise ValueError("Node coordinates must have three components.")
        label = self.next_node
        self.next_node += 1
        self.model.records.append(Nodes(np.array([label]), point.reshape(1, 3)))
        return label

    def part(self, instance_name: str) -> Part:
        """Find the part of an enabled instance."""
        instance = self.instances[instance_name]
        if instance.enabled is False:
            raise ValueError(f"Object references disabled instance '{instance_name}'.")
        return self.assembly.get_part(instance.part_name)

    def nodes_in_set(self, instance_name: str, set_name: str) -> np.ndarray:
        """Translate the part-local node set into Abaqus labels."""
        part = self.part(instance_name)
        indices = _export_array(part.set_nodes[set_name])
        if indices.size == 0:
            raise ValueError(f"Empty node set '{instance_name}.{set_name}'.")
        indices = indices.astype(np.int64).reshape(-1)
        nodes = self.node_ids[instance_name]
        if np.any(indices < 0) or np.any(indices >= nodes.size):
            raise ValueError(f"Invalid node set '{instance_name}.{set_name}'.")
        return nodes[indices]

    def _field(self, value: Any, block: BaseElement, description: str) -> np.ndarray:
        """Allow homogeneous or element-wise fields, reject Gauss variation."""
        array = _export_array(value)
        count = len(block._elems)
        gauss = block._num_gaussian
        if array.size == 1:
            return np.full(count, float(array.reshape(-1)[0]))
        if array.ndim == 1 and array.size == gauss:
            # Match the material API, which gives Gaussian axes precedence.
            if not np.all(array == array[0]):
                raise NotImplementedError(f"{description}: Gauss-point variation.")
            return np.full(count, float(array[0]))
        if array.shape in {(count,), (1, count)}:
            return array.reshape(count)
        if array.shape == (gauss, count) and np.all(array == array[:1]):
            return array[0]
        raise NotImplementedError(f"{description}: unsupported parameter field {array.shape}.")

    def _material(self, material: Materials_Base, block: BaseElement) -> np.ndarray:
        """Return the Abaqus constitutive constants for each element."""
        if type(material) is materials.LinearElastic:
            if self.nlgeom:
                self.notices.add(
                    "Abaqus *ELASTIC uses the same E and nu as LinearElastic. "
                    "Its finite-strain law differs from torchfea's St Venant-Kirchhoff law."
                )
            fields = [self._field(material.E, block, "E"),
                      self._field(material.nu, block, "nu")]
            if np.any(fields[0] <= 0) or np.any(fields[1] <= -1) or np.any(fields[1] >= .5):
                raise ValueError("Elastic material requires E > 0 and -1 < nu < 0.5.")
            return np.column_stack(fields)
        if type(material) is materials.NeoHookean:
            mu = self._field(material.mu, block, "mu")
            bulk = self._field(material.kappa, block, "kappa")
            fields = [mu / 2, self._compressibility(bulk)]
            return np.column_stack(fields)
        if type(material) is materials.MooneyRivlin:
            fields = [self._field(material.c10, block, "c10"),
                      self._field(material.c01, block, "c01"),
                      self._compressibility(self._field(material.kappa, block, "kappa"))]
            return np.column_stack(fields)
        if type(material) is materials.Yeoh:
            fields = [self._field(material.c1, block, "c1"),
                      self._field(material.c2, block, "c2"),
                      self._field(material.c3, block, "c3"),
                      self._compressibility(self._field(material.kappa, block, "kappa")),
                      np.zeros(len(block._elems)), np.zeros(len(block._elems))]
            return np.column_stack(fields)
        if type(material) is materials.Ogden:
            mu = _export_array(material.mu).reshape(-1)
            alpha = _export_array(material.alpha).reshape(-1)
            if mu.size != alpha.size or not 1 <= mu.size <= 6:
                raise NotImplementedError("Abaqus supports one to six Ogden terms.")
            bulk = self._field(material.kappa, block, "kappa")
            columns = [np.full(len(block._elems), x)
                       for pair in zip(mu, alpha) for x in pair]
            columns += [self._compressibility(bulk)]
            columns += [np.zeros(len(block._elems)) for _ in range(mu.size - 1)]
            return np.column_stack(columns)
        raise NotImplementedError(
            f"Material '{type(material).__name__}' has no supported Abaqus mapping."
        )

    @staticmethod
    def _compressibility(bulk: np.ndarray) -> np.ndarray:
        """Translate the bulk modulus into Abaqus compressibility."""
        if np.any(bulk <= 0):
            raise ValueError("Hyperelastic bulk modulus must be positive.")
        return 2.0 / bulk

    def sections(self, block: BaseElement, ids: np.ndarray) -> None:
        """Create homogeneous sections from the element material and density fields."""
        count = ids.size
        owners = np.full(count, -1, dtype=int)
        assignments = block.material_element_indices
        if not assignments and len(block.materials) != 1:
            raise NotImplementedError(
                "Abaqus export requires one material per element; summed materials "
                "cannot be exported as separate solid sections."
            )
        density = (np.zeros(count) if block.density is None else
                   self._density(block.density, count))
        for index, (mat_name, mat) in enumerate(block.materials.items()):
            local = (np.asarray(assignments[mat_name], dtype=int).reshape(-1)
                     if assignments else np.arange(count))
            if not local.size:
                continue
            if np.any(local < 0) or np.any(local >= count) or np.any(owners[local] != -1):
                raise ValueError("Material assignments overlap or contain invalid indices.")
            owners[local] = index
            constants = self._material(mat, block)
            rows = np.column_stack((constants[local], density[local]))
            unique, inverse = np.unique(rows, axis=0, return_inverse=True)
            for region, row in enumerate(unique):
                material_name = self.name("MAT")
                region_name = self.set("Elset", ids[local[inverse == region]])
                self.comment(f"Material {mat_name}: {type(mat).__name__}")
                self.model.records.append(SolidSection(region_name, material_name))
                self.material_records.append(MaterialDefinition(material_name))
                if type(mat) is materials.LinearElastic:
                    self.material_records.append(Elastic(row[0], row[1]))
                else:
                    if type(mat) is materials.NeoHookean:
                        model, order = "NEO HOOKE", 1
                    elif type(mat) is materials.MooneyRivlin:
                        model, order = "MOONEY-RIVLIN", 1
                    elif type(mat) is materials.Yeoh:
                        model, order = "YEOH", 1
                    else:
                        model, order = "OGDEN", int(mat.mu.numel())
                    self.material_records.append(Hyperelastic(model, order, row[:-1].tolist()))
                if row[-1] > 0:
                    self.material_records.append(Density(row[-1]))
        if np.any(owners == -1):
            raise ValueError("Every exported solid element needs a material assignment.")

    @staticmethod
    def _density(value: Any, count: int) -> np.ndarray:
        """Normalize scalar and per-element density to one value per cell."""
        array = _export_array(value).reshape(-1)
        if array.size == 1:
            array = np.full(count, array[0])
        if array.size != count or np.any(array < 0):
            raise ValueError("Density must be non-negative and scalar or element-wise.")
        return array

    def mesh(self) -> None:
        """Export the undeformed placed solids, their sets and their surfaces."""
        for instance_name, instance in sorted(self.instances.items()):
            if instance.enabled is False:
                continue
            part = self.part(instance_name)
            self.comment(f"Instance {instance_name} of part {instance.part_name}")
            nodes = _export_array(part.nodes)
            if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes):
                raise ValueError(f"Invalid nodes in part '{instance.part_name}'.")
            matrix = Rotation.from_rotvec(instance._rotation).as_matrix()
            points = nodes @ _export_array(matrix).T + _export_array(instance._translation)
            labels = np.arange(self.next_node, self.next_node + len(nodes))
            self.next_node += len(nodes)
            self.node_ids[instance_name] = labels
            self.model.records.append(Nodes(labels, points))
            self.set("Nset", labels)
            mapping: dict[int, int] = {}
            side_counts: dict[int, int] = {}
            for block_name, block in sorted(part.elems.items()):
                if type(block) not in _EXPORT_SOLIDS:
                    raise NotImplementedError(f"Unsupported element '{type(block).__name__}'.")
                connectivity = _export_array(block._elems).astype(np.int64)
                original_ids = _export_array(block._elems_index).astype(np.int64).reshape(-1)
                if connectivity.shape != (original_ids.size, block.num_nodes_per_elem):
                    raise ValueError(f"Invalid connectivity in '{block_name}'.")
                if np.any(connectivity < 0) or np.any(connectivity >= len(nodes)):
                    raise ValueError(f"Invalid node index in '{block_name}'.")
                if np.any(original_ids < 0) or len(np.unique(original_ids)) != len(original_ids):
                    raise ValueError(f"Invalid or duplicate element IDs in '{block_name}'.")
                if set(map(int, original_ids)) & mapping.keys():
                    raise ValueError("Element IDs must be unique within a part.")
                ids = np.arange(self.next_element, self.next_element + len(connectivity))
                self.next_element += len(connectivity)
                mapping.update(zip(map(int, original_ids), map(int, ids)))
                side_counts.update((int(e), block.num_surfaces) for e in original_ids)
                if not len(ids):
                    continue
                elset = self.name("BLOCK")
                self.model.records.append(
                    Elements(type(block).__name__, ids, labels[connectivity], elset)
                )
                self.sections(block, ids)
            if not mapping:
                raise ValueError(f"Instance '{instance_name}' contains no solid elements.")
            self.element_ids[instance_name] = mapping
            for set_name in sorted(part.set_nodes):
                if _export_array(part.set_nodes[set_name]).size:
                    self.comment(f"Node set {instance_name}.{set_name}")
                    self.set(
                        "Nset", self.nodes_in_set(instance_name, set_name))
            for set_name, element_indices in sorted(part.set_elements.items()):
                if _export_array(element_indices).size:
                    self.comment(f"Element set {instance_name}.{set_name}")
                    element_labels = _export_array(element_indices).reshape(-1)
                    self.set("Elset", [mapping[int(i)] for i in element_labels])
            for surface_name in sorted(part.surfaces.keys()):
                items = part.surfaces[surface_name]
                if not items:
                    if part.extract_surfaces(surface_name):
                        raise ValueError(
                            f"Surface '{instance_name}.{surface_name}' needs element "
                            "and side labels."
                        )
                    continue
                entries = set()
                for element_indices, side in items:
                    for eid in _export_array(element_indices).reshape(-1):
                        eid = int(eid)
                        if eid not in mapping or not 0 <= int(side) < side_counts[eid]:
                            raise ValueError(f"Invalid surface '{instance_name}.{surface_name}'.")
                        entries.add((mapping[eid], int(side) + 1))
                if entries:
                    name = self.name("SURF")
                    self.surfaces[instance_name, surface_name] = name
                    self.comment(f"Surface {instance_name}.{surface_name}")
                    self.model.records.append(Surface(
                        name, "ELEMENT", [SurfaceEntry(str(eid), f"S{side}")
                                          for eid, side in sorted(entries)]))
        if not self.node_ids:
            raise ValueError("No enabled solid instances to export.")
        for name, rp in sorted(self.references.items()):
            self.comment(f"Reference point {name}")
            self.rp_ids[name] = self.add_node(rp.node)
            self.set("Nset", [self.rp_ids[name]])

    def couple(self, node_ids: np.ndarray, rp_id: int) -> None:
        """Attach the selected nodes to an Abaqus kinematic reference point."""
        overlap = self.coupled_nodes.intersection(map(int, node_ids))
        if overlap:
            raise ValueError("Abaqus kinematic couplings cannot share dependent nodes.")
        self.coupled_nodes.update(map(int, node_ids))
        nset = self.set("Nset", node_ids)
        surface = self.name("COUPLING_SURF")
        self.model.records.append(Surface(
            surface, "NODE", [SurfaceEntry(nset, "1.")]))
        name = self.name("COUPLING")
        self.model.records.extend([Coupling(name, str(rp_id), surface),
                                   Kinematic(1, 3)])

    def constraints(self) -> None:
        """Export each enabled kinematic coupling."""
        for name, constraint in sorted(self.assembly.get_constraints().items()):
            if constraint.enabled is False:
                continue
            self.comment(f"Constraint {name}")
            if type(constraint) is not constraints.Couple:
                raise NotImplementedError(f"Unsupported constraint '{type(constraint).__name__}'.")
            self.couple(self.nodes_in_set(constraint.instance_name, constraint.set_nodes_name),
                        self.rp_ids[constraint.rp_name])

    def boundary(self) -> None:
        """Collect prescribed fixed coordinates for the static step."""
        for name, boundary in sorted(self.assembly.get_boundaries().items()):
            if boundary.enabled is False:
                continue
            if type(boundary) is boundarys.Boundary_Condition_RP:
                nodes = [self.rp_ids[boundary.rp_name]]
                upper = 6
            elif type(boundary) is boundarys.Boundary_Condition:
                nodes = self.nodes_in_set(boundary.instance_name, boundary.set_nodes_name)
                if self.coupled_nodes.intersection(map(int, nodes)):
                    raise ValueError(
                        f"Boundary '{name}' acts on kinematically coupled nodes; "
                        "apply it to the reference point for Abaqus export."
                    )
                upper = 3
            else:
                raise NotImplementedError(f"Unsupported boundary '{type(boundary).__name__}'.")
            for dof in boundary.indexDoF:
                if not 0 <= dof < upper:
                    raise ValueError(f"Invalid boundary DoF in '{name}'.")
                for node in nodes:
                    self.fixed[int(node), dof + 1] = 0.0

    def spring(self, nodes: list[int], k: float, dof: int | None = None) -> None:
        """Append an axial or coordinate spring and its stiffness."""
        if k <= 0:
            raise ValueError("Spring/penalty stiffness must be positive.")
        eid = self.next_element
        self.next_element += 1
        name = self.name("SPRING")
        spring_type = "SPRING1" if dof is not None else "SPRINGA"
        self.model.records.extend([
            Elements(spring_type, np.array([eid]), np.array([nodes]), name),
            Spring(name, k, dof),
        ])

    def penalty(self, load: loads.Penalty_DoF) -> None:
        """Translate a coordinate penalty into a spring and equivalent force."""
        fields = load._definition_fields
        name = fields.get("obj_name")
        index = fields.get("s")
        obj = self.assembly.get_object(name, fields.get("obj_type"))
        if name in self.references and obj is self.references[name]:
            if not 0 <= index < 6:
                raise ValueError("RP penalty DoF must be in [0, 5].")
            node, dof = self.rp_ids[name], index + 1
        elif name in self.instances and obj is self.instances[name]:
            labels = self.node_ids[name]
            if not 0 <= index < labels.size * 3:
                raise ValueError("Instance penalty DoF is out of range.")
            node, dof = int(labels[index // 3]), index % 3 + 1
        else:
            raise NotImplementedError(
                "Penalty_DoF export supports instances and reference points."
            )
        if node in self.coupled_nodes:
            raise ValueError("Penalty_DoF on coupled nodes must be applied at the RP for export.")
        k = _export_scalar(load.k, "penalty stiffness")
        self.spring([node], k, dof)
        self.cload[node, dof] += k * _export_scalar(load.target, "penalty target")
        if dof > 3 and self.nlgeom:
            self.notices.add(
                "Abaqus rotational springs differ from a quadratic rotation-vector "
                "penalty at finite rotations."
            )

    def axial_spring(self, load: loads.Spring_RP_RP | loads.Spring_RP_Point) -> None:
        """Translate a stress-free axial spring between its undeformed endpoints."""
        fields = load._definition_fields
        first = fields.get("rp_name")
        a = self.rp_ids[first]
        x1 = _export_array(self.references[first].node)
        if type(load) is loads.Spring_RP_RP:
            second = fields.get("rp_name2")
            b = self.rp_ids[second]
            x2 = _export_array(self.references[second].node)
        else:
            x2 = _export_array(load.point)
            b = self.add_node(x2)
            for dof in range(1, 4):
                self.fixed[b, dof] = 0.
        length = float(np.linalg.norm(x2 - x1))
        rest = _export_scalar(load.rest_length, "rest length")
        if rest < 0:
            rest = length
        if length <= 0 or not np.isclose(rest, length, rtol=1e-10, atol=1e-12):
            raise NotImplementedError(
                "SPRINGA export requires a nonzero, initially stress-free spring."
            )
        self.spring([a, b], _export_scalar(load.k, "spring stiffness"))

    def joint(self, load: loads.SphericalJoint | loads.SingleDoFJoint) -> None:
        """Map allowed motions to ideal Abaqus connectors after explicit opt-in."""
        connection = "JOIN"
        orientation = None
        if type(load) is loads.SingleDoFJoint:
            direction = _export_array(load.free_direction)
            translation = np.linalg.norm(direction[:3])
            rotation = np.linalg.norm(direction[3:])
            if translation > 0 and rotation > 0:
                raise NotImplementedError(
                    "Mixed translation/rotation SingleDoFJoint directions need "
                    "a screw connector; no native mapping is implemented."
                )
            connection = "HINGE" if rotation > 0 else "TRANSLATOR"
            axis = direction[3:] if rotation > 0 else direction[:3]
            axis = axis / np.linalg.norm(axis)
            second = np.eye(3)[np.argmin(np.abs(axis))]
            second -= np.dot(second, axis) * axis
            second /= np.linalg.norm(second)
            orientation = self.name("ORIENT")
            self.model.records.append(Orientation(
                orientation, tuple(axis), tuple(second)))
        point = _export_array(load.connection_point)
        nodes = []
        for rp_name in (load.rp_name1, load.rp_name2):
            rp = self.references[rp_name]
            node = self.rp_ids[rp_name]
            if not np.array_equal(_export_array(rp.node), point):
                anchor = self.add_node(point)
                # First BEAM MPC node is dependent; RP remains the master.
                self.model.records.append(MultiPointConstraint([
                    MpcValue("BEAM", [str(anchor), str(node)])]))
                node = anchor
            nodes.append(node)
        eid = self.next_element
        self.next_element += 1
        elset = self.name("JOINT")
        self.model.records.extend([
            Elements("CONN3D2", np.array([eid]), np.array([nodes]), elset),
            ConnectorSection(elset, connection, orientation, orientation),
        ])
        self.notices.add(
            "native_interactions=True: penalty joints are exported as ideal "
            "JOIN/HINGE/TRANSLATOR connectors with ideal constraints."
        )

    def contact(self, load: loads.Contact | loads.ContactSelf) -> None:
        """Register the surface pair for frictionless Abaqus general contact."""
        fields = load._definition_fields
        if type(load) is loads.ContactSelf:
            first = self.surfaces[fields.get("instance_name"), fields.get("surface_name")]
            second = first
        else:
            first = self.surfaces[fields.get("instance_name1"), fields.get("surface_name1")]
            second = self.surfaces[fields.get("instance_name2"), fields.get("surface_name2")]
        self.contact_pairs.add(tuple(sorted((first, second))))
        self.notices.add(
            "Contact and ContactSelf are exported as frictionless hard general "
            "contact. Penalty parameters and self-contact "
            "initial exclusion filters are not retained."
        )

    def loads(self) -> None:
        """Translate active TorchFEA loads into Abaqus static loads and interactions."""
        for name, load in sorted(self.assembly.get_loads().items()):
            if load.enabled is False:
                continue
            self.comment(f"Load {name}: {type(load).__name__}")
            fields = load._definition_fields
            if type(load) in (loads.Concentrate_Force, loads.Moment):
                node = self.rp_ids[fields.get("rp_name")]
                offset = 1 if type(load) is loads.Concentrate_Force else 4
                values = _export_array(load.parameters).reshape(-1)
                if values.size != 3:
                    raise ValueError("Force and moment loads require three components.")
                for dof, value in enumerate(values, offset):
                    self.cload[node, dof] += float(value)
            elif type(load) is loads.Pressure:
                target = fields.get("instance_name"), fields.get("surface_set")
                self.dsload[self.surfaces[target]] += _export_scalar(
                    load.parameters, "pressure"
                )
            elif type(load) is loads.BodyForce:
                instance_name = fields.get("_instance_name")
                block = self.part(instance_name).elems[fields.get("_element_name")]
                mapping = self.element_ids[instance_name]
                values = _export_array(load.parameters).reshape(-1)
                if values.size != 3:
                    raise ValueError("Body force requires three components.")
                for eid in _export_array(block._elems_index).reshape(-1):
                    for kind, value in zip(("BX", "BY", "BZ"), values):
                        self.dload[mapping[int(eid)], kind] += float(value)
            elif type(load) is loads.Penalty_DoF:
                self.penalty(load)
            elif type(load) in (loads.Spring_RP_RP, loads.Spring_RP_Point):
                self.axial_spring(load)
            elif self.native_interactions and type(load) in (
                loads.SingleDoFJoint,
                loads.SphericalJoint,
            ):
                self.joint(load)
            elif type(load) in (loads.Contact, loads.ContactSelf):
                self.contact(load)
            else:
                raise NotImplementedError(
                    f"Load '{name}' ({type(load).__name__}) has no supported Abaqus mapping. "
                    "Choose an Abaqus-supported load before exporting."
                )

    def step(self, initial: float, minimum: float, maximum: float, increments: int) -> None:
        """Append the static step, loads, boundary conditions and field outputs."""
        self.set("Elset", [eid for mapping in self.element_ids.values()
                           for eid in mapping.values()], name="TF_SOLIDS")
        self.model.records.extend(self.material_records)
        for notice in sorted(self.notices):
            self.comment(notice)
        if self.contact_pairs:
            interaction = self.name("CONTACT_PROPERTY")
            self.model.records.extend([
                SurfaceInteraction(interaction),
                SurfaceBehavior(),
                GeneralContact(),
                ContactInclusions([
                    ContactPair(first, second) for first, second in sorted(self.contact_pairs)]),
                ContactPropertyAssignment([
                    ContactProperty(first, second, interaction)
                    for first, second in sorted(self.contact_pairs)]),
            ])
        self.model.records.extend([
            StepDefinition("Static", self.nlgeom, increments),
            Static(initial, 1., minimum, maximum),
        ])
        if self.fixed:
            self.model.records.append(Boundary([
                BoundaryValue(str(node), dof, dof, value)
                for (node, dof), value in sorted(self.fixed.items())]))
        concentrated = [(key, value) for key, value in sorted(self.cload.items()) if value != 0]
        if concentrated:
            self.model.records.append(ConcentratedLoad([
                NodalForce(str(node), dof, value) for (node, dof), value in concentrated]))
        distributed = [(key, value) for key, value in sorted(self.dload.items()) if value != 0]
        if distributed:
            self.model.records.append(DistributedLoad([
                DistributedForce(str(eid), kind, value) for (eid, kind), value in distributed]))
        pressure = [(key, value) for key, value in sorted(self.dsload.items()) if value != 0]
        if pressure:
            self.model.records.append(SurfaceLoad([
                DistributedForce(surface, "P", value) for surface, value in pressure]))
        self.model.records.extend([
            Output(),
            NodeOutput(),
            ElementOutput(element_set="TF_SOLIDS"),
            RawRecord("END STEP", "*End Step\n"),
        ])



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
