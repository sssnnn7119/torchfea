#include "detail/numpy_archive.h"
#include "model_hash.h"
#include "model/elements/elements.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/part.h"

#include <torch/autograd.h>
#include <torch/script.h>

int main(int p_argc, char **p_argv)
{
    TORCH_CHECK(p_argc == 2);
    const auto directory = std::filesystem::path(p_argv[1]);
    const auto fixture = torch::jit::load((directory / "part.pt").string());
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));
    const auto nodes = (torch::arange(36, torch::kDouble).reshape({12, 3}) / 7).requires_grad_();
    {
        const at::NoGradGuard guard;
        nodes[0].copy_(torch::tensor({-0., 1.e-5, 1.e16}));
    }
    torchfea::Part part(nodes);
    const auto add = [&](const std::string &p_name, const std::string &p_kind, int64_t p_tag,
                         const std::vector<int64_t> &p_row) {
        part.add_element(torchfea::initialize_element(p_kind, torch::tensor({p_tag}, torch::kLong),
                                                      torch::tensor(p_row, torch::kLong).unsqueeze(0)),
                         p_name);
    };
    add("z", "C3D4", 12, {3, 2, 1, 0});
    add("a", "C3D4", 25, {1, 2, 3, 4});
    add("w", "C3D6", 90, {0, 1, 2, 5, 6, 7});
    add("b", "C3D8", 62, {0, 1, 2, 3, 4, 5, 6, 7});
    part.add_node_set("z", torch::tensor({4, 2, 1, 2}));
    part.add_node_set("a", torch::arange(12));
    part.add_element_set("z", torch::tensor({90, 12}));
    part.add_element_set("a", torch::tensor({25, 62}));
    part.add_surface_set("face", {{torch::tensor({12, 25}), 1}});
    part.merge_elements({"a", "z"}, "tet");
    part.merge_elements({"w"}, "wedge");
    const auto density = torch::tensor(3.).requires_grad_();
    const auto material = std::make_shared<torchfea::LinearElastic>(torch::tensor(10.), torch::tensor(.3));
    const auto old = part.m_elems.at("tet");
    old->density(density);
    old->set_materials(material, "one", torch::tensor({1}));
    part.convert_linear_to_quadratic_elements({"tet", "wedge", "b"}, {"tet", "wedge2", "b"});
    const auto block = part.m_elems.at("tet");
    TORCH_CHECK(block->density().is_same(density) && block->m_materials.at("one") == material);
    old->m_material_element_indices.at("one").zero_();
    TORCH_CHECK(block->m_material_element_indices.at("one").item<int64_t>() == 1);
    TORCH_CHECK(part.m_mid_pt_idxmap_torch.equal(fixture.attr("midpoints").toTensor()));
    TORCH_CHECK(part.m_nodes.equal(fixture.attr("nodes").toTensor()));
    const auto grad = torch::autograd::grad({part.m_nodes.square().sum()}, {nodes}).at(0);
    TORCH_CHECK(grad.equal(fixture.attr("grad").toTensor()));
    const auto original = torchfea::detail::load_npz(directory / "python-part.npz");
    const auto restored =
        std::dynamic_pointer_cast<torchfea::Part>(torchfea::Serializable::_deserialize(original.at("data")));
    TORCH_CHECK(torchfea::controller_model_hash(*restored) == original.at("model_hash").toStringRef());
    TORCH_CHECK(restored->m_mid_pt_idxmap == part.m_mid_pt_idxmap);
    torchfea::detail::savez_compressed(directory / "native-part.npz", {{"data", restored->_serialize()}});
    torchfea::Part fixed_sets(nodes);
    fixed_sets.add_element(
        torchfea::initialize_element("C3D4", torch::tensor({0}), torch::tensor({{0, 1, 2, 3}})), "tet");
    const auto selection = torch::tensor({3, 0, 1});
    fixed_sets.add_node_set("boundary", selection);
    fixed_sets.convert_linear_to_quadratic_elements({"tet"}, {"tet"}, false);
    TORCH_CHECK(fixed_sets.m_set_nodes.at("boundary").equal(selection));
    part.export_inp(directory / "actual.inp", "mixed");
}
