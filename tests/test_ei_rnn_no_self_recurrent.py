"""Structural mask: J diagonal stays zero when allow_self_recurrent=False."""

import torch

from drnn.models.ei_rnn import EIRNN, divisive_pv_input


def test_no_self_recurrent_diagonal_stays_zero_after_projection() -> None:
    model = EIRNN(
        input_size=4,
        hidden_size=12,
        output_size=2,
        excitatory_fraction=0.5,
        pv_fraction=0.5,
        e_to_e_init_connection_prob=0.5,
        allow_som_to_som_recurrent=True,
        allow_self_recurrent=False,
    )
    assert not model.weight_mask.diagonal().any()
    assert model.J.data.diagonal().abs().max().item() == 0.0

    with torch.no_grad():
        model.J.data += 0.1
    model.project_recurrent_weights()

    assert not model.weight_mask.diagonal().any()
    assert model.J.data.diagonal().abs().max().item() == 0.0


def test_legacy_positive_pv_load_matches_negative_rollout() -> None:
    torch.manual_seed(0)
    model = EIRNN(
        input_size=4,
        hidden_size=12,
        output_size=2,
        excitatory_fraction=0.5,
        pv_fraction=0.5,
        allow_som_to_som_recurrent=True,
        allow_self_recurrent=False,
    )
    assert bool((model.J.data[:, model.pv_mask] <= 0).all())
    j_pv = model.J.data[:, model.pv_mask]
    rates = torch.rand(2, int(model.pv_mask.sum()))
    legacy_u = torch.mm(rates, (-j_pv).clamp(min=0.0).t())
    assert torch.allclose(divisive_pv_input(j_pv, rates), legacy_u)
    inputs = torch.randn(2, 5, 4)
    x0 = torch.randn(2, model.hidden_size)
    with torch.no_grad():
        z_ref, r_ref, x_ref = model(inputs, initial_state=x0)
        legacy = {key: value.detach().clone() for key, value in model.state_dict().items()}
        legacy_j = legacy["J"].clone()
        legacy_j[:, model.pv_mask] *= -1
        legacy["J"] = legacy_j

    model.load_state_dict(legacy)
    assert bool((model.J.data[:, model.pv_mask] <= 0).all())
    with torch.no_grad():
        z, r, x = model(inputs, initial_state=x0)
    assert torch.allclose(z, z_ref)
    assert torch.allclose(r, r_ref)
    assert torch.allclose(x, x_ref)

    pv_after_first_load = model.J.data[:, model.pv_mask].clone()
    model.load_state_dict(
        {key: value.detach().clone() for key, value in model.state_dict().items()}
    )
    assert torch.equal(model.J.data[:, model.pv_mask], pv_after_first_load)
