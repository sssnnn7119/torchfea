"""Contact formula regression, manual derivatives and differentiable COO output."""
import pytest
import torch
import math

from benchmarks._contact_cases import make_case, dense_response
from benchmarks import _contact_legacy as legacy
from torchfea.model.loads import Contact, ContactSelf
from torchfea.model.loads import contact as implementation
from torchfea.interfaces import Serializable


@pytest.fixture(autouse=True)
def double_precision_single_thread():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("self_contact", [False, True])
@pytest.mark.parametrize("surface", ["T3", "T6", "Q4", "Q8"])
def test_unchanged_potential_and_planar_response(self_contact, surface):
    cls = ContactSelf if self_contact else Contact
    old_cls = legacy.LegacyContactSelf if self_contact else legacy.LegacyContact
    case = make_case(cls, elements=3, surface=surface, self_contact=self_contact)
    old = make_case(old_cls, elements=3, surface=surface, self_contact=self_contact)
    case.load.pair_batch_size = 2
    actual = dense_response(case, case.load.get_stiffness(case.rgc))
    expected = dense_response(old, old.load.get_stiffness(old.rgc))
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-13, rtol=1e-10)
    torch.testing.assert_close(case.load.get_potential_energy(case.rgc), old.load.get_potential_energy(old.rgc))
    pairs = {tuple(p) for p in case.load._point_pairs.T.tolist()}
    assert pairs == {tuple(p) for p in old.load._point_pairs.T.tolist()}


@pytest.mark.parametrize("self_contact,surface,second_surface", [
    (False, "T3", "T3"), (False, "T3", "T6"), (False, "T6", "T6"),
    (False, "Q4", "Q4"), (False, "Q4", "Q8"), (False, "Q8", "Q8"),
    (True, "T3", "T3"), (True, "T6", "T6"), (True, "Q4", "Q4"), (True, "Q8", "Q8"),
])
def test_manual_force_and_tangent_against_potential(self_contact, surface, second_surface):
    case = make_case(ContactSelf if self_contact else Contact, elements=1,
                     surface=surface, second_surface=second_surface,
                     self_contact=self_contact, angle=.8, curved=True)
    old = make_case(legacy.LegacyContactSelf if self_contact else legacy.LegacyContact,
                    elements=1, surface=surface, second_surface=second_surface,
                    self_contact=self_contact, angle=.8, curved=True)
    # Curved self-contact previously mixed g/G in the angular derivative.
    # The potential itself is unchanged; its derivatives are the oracle here.
    torch.testing.assert_close(case.load.get_potential_energy(case.rgc), old.load.get_potential_energy(old.rgc))
    response = case.load.get_stiffness(case.rgc)
    force, tangent = dense_response(case, response)
    q = torch.cat([u.flatten() for u in case.rgc]).requires_grad_()

    def energy(q):
        blocks = q.split([u.numel() for u in case.rgc])
        return case.load.get_potential_energy([b.reshape(u.shape) for b, u in zip(blocks, case.rgc)])

    # Autograd is an independent test oracle only; production derivatives are manual.
    torch.testing.assert_close(force, torch.autograd.functional.jacobian(energy, q), atol=1e-11, rtol=1e-8)
    torch.testing.assert_close(tangent, torch.autograd.functional.hessian(energy, q), atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(tangent, tangent.T, atol=1e-12, rtol=1e-10)
    assert response[0].dtype == response[2].dtype == torch.int64
    assert response[2].shape == (2, response[3].numel())
    assert response[1].layout == response[3].layout == torch.strided


@pytest.mark.parametrize("self_contact", [False, True])
def test_force_only_processes_every_batch_and_skips_hessians(self_contact, monkeypatch):
    case = make_case(ContactSelf if self_contact else Contact, elements=8, self_contact=self_contact)
    case.load.pair_batch_size = 3
    full_force, full_tangent = dense_response(case, case.load.get_stiffness(case.rgc))
    function = implementation._surface_derivatives
    calls = []

    def first_derivatives_only(surface, nodes, elements, second):
        assert not second
        calls.append(elements.numel())
        return function(surface, nodes, elements, second)

    monkeypatch.setattr(implementation, "_surface_derivatives", first_derivatives_only)
    fi, fv = case.load.get_stiffness(case.rgc, if_onlyforce=True)
    force = fv.new_zeros(case.dofs).scatter_add(0, fi, fv)
    torch.testing.assert_close(force, full_force)
    assert len(calls) > 2
    assert max(calls) <= 3
    assert full_tangent.abs().max() > 0


@pytest.mark.parametrize("self_contact", [False, True])
@pytest.mark.parametrize("gap,angle", [(20., 0.), (2., 0.), (.3, math.pi)])
def test_empty_contact_keeps_device_dtype_and_coo_shapes(self_contact, gap, angle):
    case = make_case(ContactSelf if self_contact else Contact, elements=1, self_contact=self_contact, gap=gap, angle=angle)
    fi, fv, ki, kv = case.load.get_stiffness(case.rgc)
    assert fi.shape == fv.shape == kv.shape == (0,)
    assert ki.shape == (2, 0)
    assert fv.dtype == kv.dtype == case.rgc[0].dtype
    assert fi.device == ki.device == fv.device == case.rgc[0].device
    torch.testing.assert_close(case.load.get_potential_energy(case.rgc), fv.new_zeros(()))


@pytest.mark.parametrize("self_contact", [False, True])
def test_original_active_pair_threshold(self_contact):
    case = make_case(ContactSelf if self_contact else Contact, elements=1, self_contact=self_contact)
    case.load.penalty_distance_f = 1e-16
    force = case.load.get_stiffness(case.rgc, if_onlyforce=True)[1]
    assert (force.numel() == 0) == self_contact
    assert case.load.get_potential_energy(case.rgc) < 0


@pytest.mark.parametrize("self_contact", [False, True])
def test_batch_setting_and_runtime_views_after_serialization(self_contact):
    case = make_case(ContactSelf if self_contact else Contact, elements=2, self_contact=self_contact)
    case.load.pair_batch_size = 1
    restored = Serializable._deserialize(case.load._serialize())
    restored.set_RGC_index(0)
    restored.initialize(case.assembly)
    assert restored.pair_batch_size == 1
    expected = dense_response(case, case.load.get_stiffness(case.rgc))
    actual = dense_response(case, restored.get_stiffness(case.rgc))
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-6)


@pytest.mark.parametrize("self_contact", [False, True])
def test_coo_preserves_state_parameter_and_geometry_gradients(self_contact, monkeypatch):
    case = make_case(ContactSelf if self_contact else Contact, elements=1, surface="T6",
                     self_contact=self_contact, angle=.8, curved=True, requires_grad=True)
    case.load._parameters = case.load._parameters.detach().requires_grad_()
    inputs = (*case.rgc, case.load._parameters, case.assembly.first.nodes)
    if not self_contact:
        inputs += (case.assembly.second.nodes,)

    def no_sparse(*args, **kwargs):
        raise AssertionError("Contact must return ordinary COO tensors.")

    monkeypatch.setattr(torch, "sparse_coo_tensor", no_sparse)
    response = case.load.get_stiffness(case.rgc)
    force, tangent = dense_response(case, response)
    direction = torch.linspace(-.3, .7, case.dofs)
    loss = (force * direction).sum() + .1 * (direction @ tangent @ direction)
    actual = torch.autograd.grad(loss, inputs, retain_graph=True)
    energy = case.load.get_potential_energy(case.rgc)
    gradient = torch.autograd.grad(energy, case.rgc, create_graph=True)
    directional = sum((g.flatten() * d).sum() for g, d in zip(gradient, direction.split([u.numel() for u in case.rgc])))
    second = torch.autograd.grad(directional, case.rgc, create_graph=True)
    reference_loss = directional + .1 * sum((g.flatten() * d).sum() for g, d in zip(second, direction.split([u.numel() for u in case.rgc])))
    expected = torch.autograd.grad(reference_loss, inputs)
    for x, y in zip(actual, expected):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, atol=1e-9, rtol=1e-7)


def test_batch_size_independence_and_global_offsets():
    case = make_case(Contact, elements=5, surface="Q4", angle=.8, curved=True)
    case.assembly._RGC_list_indexStart = [7, case.assembly.first.nodes.numel() + 13, case.dofs + 20]
    case.load.pair_batch_size = 1
    small = dense_response(case, case.load.get_stiffness(case.rgc))
    case.load.pair_batch_size = 256
    large = dense_response(case, case.load.get_stiffness(case.rgc))
    for x, y in zip(small, large):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-9)


@pytest.mark.parametrize("surface", ["T3", "Q4"])
def test_many_inactive_candidates_reuse_energy_geometry(surface, monkeypatch):
    # Regression from the extension actuator: many nearby faces survive the
    # initial-normal test, but their separations make the contact energy zero.
    case = make_case(ContactSelf, elements=64, surface=surface,
                     self_contact=True, gap=2.)
    calls = []
    evaluate = implementation._surface_values

    def counted_values(*args, **kwargs):
        calls.append(1)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(implementation, "_surface_values", counted_values)
    with torch.no_grad():
        energy = case.load.get_potential_energy(case.rgc)
    assert energy == 0
    assert case.load._point_pairs.shape[1] > case.load._batch_size
    # Compute the surface geometry once, rather than twice per 256 candidate pairs.
    assert len(calls) == 1
    assert case.load._value_batch_size > case.load._batch_size
    assert case.load.get_stiffness(case.rgc)[1].numel() == 0


@pytest.mark.parametrize("surface", ["T3", "T6", "Q4", "Q8"])
def test_energy_batch_limits_preserve_value_and_gradient(surface):
    from benchmarks._contact_previous import PreviousContactSelf

    case = make_case(ContactSelf, elements=4, surface=surface, self_contact=True,
                     curved=True, angle=.8)
    previous = make_case(PreviousContactSelf, elements=4, surface=surface,
                         self_contact=True, curved=True, angle=.8)
    previous.load.pair_batch_size = 2
    for fixture in (case, previous):
        for u in fixture.rgc:
            u.requires_grad_()
        fixture.load._parameters.requires_grad_()
    energy = case.load.get_potential_energy(case.rgc)
    reference = previous.load.get_potential_energy(previous.rgc)
    torch.testing.assert_close(energy, reference, atol=1e-13, rtol=1e-11)
    actual = torch.autograd.grad(energy, (*case.rgc, case.load._parameters))
    expected = torch.autograd.grad(reference, (*previous.rgc, previous.load._parameters))
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_device_and_backward():
    with torch.device("cuda"):
        case = make_case(Contact, elements=2, surface="Q4")
        for q in case.rgc:
            q.requires_grad_()
        fi, fv, ki, kv = case.load.get_stiffness(case.rgc)
        assert fi.is_cuda and fv.is_cuda and ki.is_cuda and kv.is_cuda
        gradients = torch.autograd.grad(fv.square().sum() + kv.square().sum(), case.rgc)
        assert all(torch.isfinite(g).all() for g in gradients)
