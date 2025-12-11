# test_lbm.py
import numpy as np
import numpy.testing as npt
import pytest
import simulation.lattice_boltzmann_simulation as lbm


"""Make tests deterministic by seeding numpy RNG before each test."""
@pytest.fixture(autouse=True)
def rng_seed():
    np.random.seed(12345)
    yield

def test_init_lbm_small_shapes_and_barrier():
    H, W = 20, 40
    state = lbm.init_lbm_small(H, W)

    # Check keys exist
    expected_keys = {'n0','nN','nS','nE','nW','nNE','nNW','nSE','nSW',
                     'rho','ux','uy',
                     'barrier','barrierN','barrierS','barrierE','barrierW',
                     'barrierNE','barrierNW','barrierSE','barrierSW'}
    assert expected_keys.issubset(set(state.keys()))

    # Check shapes
    for k in ['n0','nN','nS','nE','nW','nNE','nNW','nSE','nSW','rho','ux','uy']:
        assert state[k].shape == (H, W), f"{k} wrong shape"

    # Barrier is boolean and exactly one column has the vertical barrier of height 16 (8 up + 8 down)
    barrier = state['barrier']
    assert barrier.dtype == bool
    # barrier vertical segment should be 16 contiguous cells (from (H//2)-8 to (H//2)+8 - exclusive upper)
    # Because init uses barrier[(H//2)-8:(H//2)+8, mid] = True -> that's 16 rows True in a column
    col_counts = np.sum(barrier, axis=0)
    # Exactly one column should have count 16 and others 0
    assert np.count_nonzero(col_counts == 16) == 1
    assert np.count_nonzero(col_counts != 0) == 1

    # Sanity: densities are finite and positive
    for k in ['n0','nN','nS','nE','nW','nNE','nNW','nSE','nSW','rho']:
        arr = state[k]
        assert np.all(np.isfinite(arr))
        assert np.all(arr >= 0)

def test_stream_conserves_mass_and_applies_bounce():
    H, W = 20, 40
    state = lbm.init_lbm_small(H, W)

    # Copy old populations for comparison (stream modifies in-place)
    pops = {k: state[k].copy() for k in ['nN','nS','nE','nW','nNE','nNW','nSE','nSW','n0']}

    total_before = sum(np.sum(pops[k]) for k in pops)
    # Run stream
    lbm.stream(state)

    # After streaming, total mass over all population fields should be unchanged (periodic streaming + bounce)
    pops_after = {k: state[k].copy() for k in ['nN','nS','nE','nW','nNE','nNW','nSE','nSW','n0']}
    total_after = sum(np.sum(pops_after[k]) for k in pops_after)
    npt.assert_allclose(total_after, total_before, rtol=0, atol=1e-12)

    # Check the bounce rule for at least one barrier cell:
    # For a barrier cell (i,j), after streaming, nN at shifted barrierN position should equal old nS at barrier.
    barrier = state['barrier']
    # find one barrier index
    idxs = np.argwhere(barrier)
    assert idxs.size > 0
    i, j = idxs[0]
    # compute rolled indices used by stream:
    # barrierN = np.roll(barrier, 1, axis=0)
    iN = (i + 1) % H
    # after stream, nN[barrierN] should be equal to previous nS[barrier]
    # We stored previous pops['nS']
    nN_after = state['nN'][iN, j]
    nS_before = pops['nS'][i, j]
    npt.assert_allclose(nN_after, nS_before, rtol=0, atol=1e-12)

def test_collide_updates_macros_and_inflow_bcs():
    H, W = 20, 40
    state = lbm.init_lbm_small(H, W)

    # Run collide
    lbm.collide(state)

    # Check that rho, ux, uy exist and have correct shape
    assert 'rho' in state and 'ux' in state and 'uy' in state
    assert state['rho'].shape == (H, W)
    assert state['ux'].shape == (H, W)
    assert state['uy'].shape == (H, W)

    # Recompute rho from populations and compare
    recomputed_rho = (state['n0'] + state['nN'] + state['nS'] + state['nE'] + state['nW'] +
                      state['nNE'] + state['nSE'] + state['nNW'] + state['nSW'])
    npt.assert_allclose(state['rho'], recomputed_rho, rtol=1e-12, atol=0)

    # Inflow boundary conditions should be applied at column 0 for nE, nW, nNE, nSE, nNW, nSW
    # expected value is the same expression used in collide
    expected_nE0 = lbm.one9th * (1 + 3*lbm.u0 + 4.5*lbm.u0**2 - 1.5*lbm.u0**2)
    expected_nW0 = lbm.one9th * (1 - 3*lbm.u0 + 4.5*lbm.u0**2 - 1.5*lbm.u0**2)
    expected_ne36_pos = lbm.one36th * (1 + 3*lbm.u0 + 4.5*lbm.u0**2 - 1.5*lbm.u0**2)
    expected_ne36_neg = lbm.one36th * (1 - 3*lbm.u0 + 4.5*lbm.u0**2 - 1.5*lbm.u0**2)

    npt.assert_allclose(state['nE'][:,0], expected_nE0, rtol=0, atol=1e-12)
    npt.assert_allclose(state['nW'][:,0], expected_nW0, rtol=0, atol=1e-12)
    npt.assert_allclose(state['nNE'][:,0], expected_ne36_pos, rtol=0, atol=1e-12)
    npt.assert_allclose(state['nSE'][:,0], expected_ne36_pos, rtol=0, atol=1e-12)
    npt.assert_allclose(state['nNW'][:,0], expected_ne36_neg, rtol=0, atol=1e-12)
    npt.assert_allclose(state['nSW'][:,0], expected_ne36_neg, rtol=0, atol=1e-12)

def test_curl_basic_case():
    # small explicit test for curl formula
    ux = np.array([[0.0, 1.0, 2.0],
                   [3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0]])
    uy = np.array([[1.0, 0.0, -1.0],
                   [2.0, 0.0, -2.0],
                   [3.0, 0.0, -3.0]])

    # compute expected using the definition (explicitly replicate function's roll operations)
    expected = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)
                - np.roll(ux, -1, axis=0) + np.roll(ux, 1, axis=0))

    got = lbm.curl(ux, uy)
    npt.assert_allclose(got, expected, atol=1e-12)

