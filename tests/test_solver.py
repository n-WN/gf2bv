"""Regression tests for the two m4ri_solve paths (single vs affine-space).

Covers the three shapes that the reviewer flagged as lacking coverage:

1. Satisfiable, over-determined  — the common benchmark shape.
2. Inconsistent                  — must return None in both modes.
3. Underdetermined               — the fast `solve_one` path must return *some*
                                   valid solution (not necessarily unique), and
                                   the `solve_raw_space` path must describe the
                                   full affine space containing it.
"""

from __future__ import annotations

import random

import pytest

from gf2bv import LinearSystem
from gf2bv._internal import m4ri_solve


def _verify(eqs: list[int], cols: int, sol: int) -> bool:
    """Check sol satisfies every equation: bit0(e) ⊕ popcount((e>>1) & sol) == 0."""
    for e in eqs:
        affine = e & 1
        linear = (e >> 1) & ((1 << cols) - 1)
        if affine ^ ((linear & sol).bit_count() & 1) != 0:
            return False
    return True


def _in_span(target: int, basis) -> bool:
    """True iff `target` is in the GF(2)-linear span of `basis`.

    Incremental RREF: for each basis vector, reduce it by the accumulated
    pivot set, then if non-zero record it as a new pivot at its leading bit.
    Finally reduce `target` by the pivot set — it lies in the span iff it
    reduces to 0.
    """
    pivots: list[int] = []
    leads: list[int] = []
    for v in basis:
        v = int(v)
        for lead, p in zip(leads, pivots):
            if (v >> lead) & 1:
                v ^= p
        if v == 0:
            continue
        pivots.append(v)
        leads.append(v.bit_length() - 1)
    t = int(target)
    for lead, p in zip(leads, pivots):
        if (t >> lead) & 1:
            t ^= p
    return t == 0


def _random_system(
    n_vars: int,
    n_eqs: int,
    *,
    seed: int,
    planted: bool = True,
) -> tuple[list[int], int | None]:
    """Build `n_eqs` random GF(2) equations on `n_vars` variables.

    When `planted`, a random solution is generated and every equation is made
    consistent with it, so the system is always satisfiable.
    """
    rng = random.Random(seed)
    sol = rng.getrandbits(n_vars) if planted else None
    eqs: list[int] = []
    for _ in range(n_eqs):
        coeffs = rng.getrandbits(n_vars)
        if planted:
            affine = (coeffs & sol).bit_count() & 1
        else:
            affine = rng.getrandbits(1)
        eqs.append(affine | (coeffs << 1))
    return eqs, sol


SATISFIABLE_SHAPES = [
    pytest.param(32, 64, id="overdetermined-small"),
    pytest.param(128, 200, id="overdetermined-medium"),
    pytest.param(64, 64, id="square"),
    pytest.param(32, 8, id="underdetermined"),
]


@pytest.mark.parametrize("n_vars,n_eqs", SATISFIABLE_SHAPES)
@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_solve_one_satisfies_equations(n_vars, n_eqs, seed):
    eqs, _ = _random_system(n_vars, n_eqs, seed=seed)
    sol = m4ri_solve(eqs, n_vars, 0)
    assert sol is not None, "random consistent system must have a solution"
    assert _verify(eqs, n_vars, sol)


@pytest.mark.parametrize("n_vars,n_eqs", SATISFIABLE_SHAPES)
@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_solve_space_origin_satisfies_equations(n_vars, n_eqs, seed):
    eqs, _ = _random_system(n_vars, n_eqs, seed=seed)
    space = m4ri_solve(eqs, n_vars, 1)
    assert space is not None
    origin = int(space.origin)
    assert _verify(eqs, n_vars, origin)


@pytest.mark.parametrize("n_vars,n_eqs", SATISFIABLE_SHAPES)
@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_solve_one_equivalent_to_solve_space(n_vars, n_eqs, seed):
    """Both paths must describe the same affine solution set.

    We require three things:
      - both agree on satisfiability,
      - each returned representative satisfies the system,
      - `sol_one` lies in `origin ^ span(basis)` (so the fast path has not
        picked a point outside the space the old path would enumerate, which
        would indicate either mismatched kernels or a truncated basis).
    """
    eqs, _ = _random_system(n_vars, n_eqs, seed=seed)
    sol_one = m4ri_solve(eqs, n_vars, 0)
    space = m4ri_solve(eqs, n_vars, 1)
    assert (sol_one is None) == (space is None)
    assert sol_one is not None
    origin = int(space.origin)
    assert _verify(eqs, n_vars, sol_one)
    assert _verify(eqs, n_vars, origin)
    # Every basis vector must itself lie in the kernel of the linear part.
    for b in space.basis:
        assert _verify(eqs, n_vars, origin ^ int(b))
    # The difference `sol_one ^ origin` must be expressible as a XOR of some
    # subset of basis vectors — otherwise the two paths describe different
    # affine spaces.
    assert _in_span(sol_one ^ origin, space.basis)


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_inconsistent_system_returns_none(seed):
    # Start from a consistent random system, then flip the affine bit of one
    # equation whose coefficients are all zero — giving "0 = 1".
    n_vars, n_eqs = 64, 80
    eqs, _ = _random_system(n_vars, n_eqs, seed=seed)
    eqs.append(1)  # 0·x = 1 — never satisfiable
    assert m4ri_solve(eqs, n_vars, 0) is None
    assert m4ri_solve(eqs, n_vars, 1) is None


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_inconsistent_via_contradicting_rows(seed):
    # Pair-of-equations contradiction: same coeffs, different affine.
    rng = random.Random(seed)
    n_vars = 64
    coeffs = rng.getrandbits(n_vars)
    eqs = [(coeffs << 1) | 0, (coeffs << 1) | 1]
    assert m4ri_solve(eqs, n_vars, 0) is None


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_underdetermined_space_has_expected_dimension(seed):
    # 32 vars, 4 random linearly-independent-ish equations: solution space is
    # almost surely 32 - rank-dimensional. We only assert dim >= 32 - n_eqs.
    n_vars, n_eqs = 32, 4
    eqs, _ = _random_system(n_vars, n_eqs, seed=seed)
    space = m4ri_solve(eqs, n_vars, 1)
    assert space is not None
    assert space.dimension >= n_vars - n_eqs


def test_mt19937_recovery_benchmark_case():
    """End-to-end: the canonical MT19937 state-recovery benchmark shape."""
    from gf2bv.crypto.mt import MT19937

    rand = random.Random(3142)
    state = tuple(rand.getstate()[1][:-1])
    outputs = [rand.getrandbits(32) for _ in range(624)]

    lin = LinearSystem([32] * 624)
    mt = lin.gens()
    rng = MT19937(mt)
    zeros = [rng.getrandbits(32) ^ out for out in outputs] + [mt[0] ^ 0x80000000]
    sol = lin.solve_one(zeros)
    assert sol == state
