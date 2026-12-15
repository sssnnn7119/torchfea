"""Public package paths must resolve to the same model classes used by the bindings."""

import importlib
import unittest

import torchfea as fe
from torchfea.elements.dimension3.c3d20 import C3D20Definition
from torchfea.loads.pressure import PressureDefinition
from torchfea.materials.linear_elastic import LinearElasticParameters
from torchfea.solver.static import StaticResult


class NamespaceTest(unittest.TestCase):
    def test_group_and_leaf_imports(self):
        self.assertIs(PressureDefinition, fe.loads.PressureDefinition)
        self.assertIs(LinearElasticParameters, fe.materials.LinearElasticParameters)
        self.assertIs(C3D20Definition, fe.elements.C3D20Definition)
        self.assertIs(StaticResult, fe.solver.StaticResult)
        self.assertIs(
            fe.sensitivity.StaticSensitivityAnalyzer, fe.StaticSensitivityAnalyzer
        )
        self.assertIs(fe.elements.dimension3.C3D20, fe.C3D20)

    def test_model_families(self):
        for module, name in (
            ("assembly.instance", "Instance"),
            ("assembly.reference_point", "ReferencePoint"),
            ("loads.pressure", "Pressure"),
            ("loads.contact_self", "ContactSelf"),
            ("boundarys.boundary_condition", "BoundaryCondition"),
            ("constraints.couple", "Couple"),
            ("elements.dimension3.c3d20", "C3D20"),
            ("materials.linear_elastic", "LinearElastic"),
            ("topology.weighted_material", "WeightedMaterial"),
            ("topology.fskew_penalty", "FSkewPenalty"),
        ):
            with self.subTest(module=module):
                leaf = importlib.import_module("torchfea." + module)
                group = getattr(fe, module.split(".")[0])
                model = getattr(leaf, name)
                self.assertIs(getattr(group, name), model)
                self.assertIs(getattr(fe, name), model)
                self.assertFalse(hasattr(model, "Runtime"))
                for suffix in ("Definition", "Parameters"):
                    record = getattr(leaf, name + suffix)
                    self.assertIs(getattr(group, name + suffix), record)
                    self.assertIs(getattr(model, suffix), record)

    def test_mixed_imports(self):
        params = LinearElasticParameters(10.0, 0.3)
        material = fe.materials.LinearElasticDefinition(params)
        block = fe.elements.C3D4Definition([[0, 1, 2, 3]], material)
        part = fe.part.PartDefinition(
            fe.PartParameters([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        )
        part.add_element(block, "solid")
        assembly = fe.assembly.AssemblyDefinition()
        assembly.add_part(part, "beam")
        assembly.add_instance(fe.InstanceDefinition("beam"), "beam")
        controller = fe.FEAController(assembly, fe.solver.static.StaticOptions())
        element = controller.initialize().get_part("beam").get_element("solid")
        self.assertIsInstance(element, fe.elements.dimension3.C3D4)
        self.assertIsInstance(element.material, fe.materials.LinearElastic)


if __name__ == "__main__":
    unittest.main()
