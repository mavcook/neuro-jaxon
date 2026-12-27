"""Threshold of an MRG fibre through the whole coupled time step (requires jaxley)."""
import numpy as np
import jax.numpy as jnp
import pytest

pytest.importorskip("jaxley")

from jaxley.solver_gate import solve_gate_exponential
from jaxon.channels.mrg_axnode import AxnodeMyel
from jaxon.fibers import mrg
from jaxon.stim import batch_solve as bs
from jaxon.stim.extracellular_coupled import find_threshold

DT = 0.005
N_STEPS = 400


def _membrane_fn(fs):
    """The membrane step of batch_solve, in the form integrate() takes."""
    def membrane_fn(Vm, state, dt):
        rates = AxnodeMyel._alpha_beta(Vm, bs._CELSIUS)
        m, h, mp, s = (solve_gate_exponential(gate, dt, alpha, beta)
                       for gate, (alpha, beta) in zip(state, rates))

        S_cm2_to_uS = fs.A_in_cm2 * 1e6
        g_na = bs._GNABAR * m**3 * h + bs._GNAPBAR * mp**3
        g_k = bs._GKBAR * s
        g_node = (g_na + g_k + bs._GL) * S_cm2_to_uS
        i_node = (g_na * (Vm - bs._ENA) + g_k * (Vm - bs._EK)
                  + bs._GL * (Vm - bs._EL)) * S_cm2_to_uS
        g_pas = fs.g_pas * S_cm2_to_uS
        i_pas = g_pas * (Vm - mrg.V_REST)

        g_eff = jnp.where(fs.is_node, g_node, g_pas)
        i_ion = jnp.where(fs.is_node, i_node, i_pas)
        return g_eff, i_ion, (m, h, mp, s)
    return membrane_fn


def test_mrg_threshold():
    _, geom = mrg.build_mrg(diameter=10.0, n_nodes=21)
    fs = bs.build_fiber_statics(geom, DT)
    state0 = tuple(gate[0] for gate in bs.initial_states_batch([geom]))

    pulse = np.zeros(N_STEPS)
    pulse[200:220] = 1.0                                       # 0.1 ms
    pulse_prev = np.concatenate([[0.0], pulse[:-1]])

    x_um = np.asarray(mrg.section_centers_um(geom))
    distance_m = np.hypot(x_um - x_um.mean(), 1000.0) * 1e-6   # electrode 1 mm from the middle
    Ve_unit = -1.0 / (4 * np.pi * 0.3 * distance_m)            # mV at -1 mA, 0.3 S/m

    threshold = find_threshold(fs._asdict(), lambda: (_membrane_fn(fs), state0),
                               Ve_unit, jnp.asarray(pulse), DT)
    assert abs(threshold - -0.18315) < 2e-4

    # The batched path must agree: silent just below that current, firing just above it.
    Ve_scales = np.array([0.99, 1.01]) * -threshold
    peak_m = bs.batch_integrate_m_max_fd(
        bs.stack_fiber_statics([geom, geom], DT),
        bs.initial_states_batch([geom, geom]),
        jnp.asarray(Ve_scales[:, None] * Ve_unit),
        jnp.asarray(pulse),
        jnp.asarray(pulse_prev),
        DT,
    )
    end_node = mrg.node_indices(geom)[-2]
    assert list(np.asarray(peak_m)[:, end_node] > 0.5) == [False, True]
