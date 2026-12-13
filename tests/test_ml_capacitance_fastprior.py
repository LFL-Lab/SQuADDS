"""The fast physics-prior solver (0.5.4): the same answers as 0.5.3, and not slower.

Reference: ``reference.npz`` holds QCap's matrices computed by squadds 0.5.3 itself (a checkout of tag v0.5.3, its default
solver, 2 threads) on the machine named in ``reference.json``. Layouts: the four examples, the 1-, 5- and 9-qubit lattices,
a 2 x 2 crop of the 100-qubit chip (k2) and a 4-fold symmetric 9-pad layout (four canonical frames).

Parity (integration: needs QCap). G1 = max relative change over the entries of 0.1 fF or more.
- In this process, ``TLSQ_PRIOR_FAST=0`` (the 0.5.3 solver) against the CPU solver (eB): G1 <= 1e-6.
- Against the stored 0.5.3 matrices (both the 0.5.3 solver and eB run here): 1e-6 on macOS arm64 (measured at most 2.5e-7
  on the CI runner, an M1); 2e-3 elsewhere, twice the largest difference measured on the CI runners (1.01e-3 on lattice_9q,
  MAE 2.3e-4 fF, RMSE 8.3e-4 fF, Linux x86 and Windows x86, 2026-12-12). That difference is the platform's (the 0.5.3
  solver on the same runner differs from the stored matrices by the same amount), not the fast solver's: the in-process
  check above holds it to 1e-6.
- CUDA (Linux): the GPU solver (g60LU, the default there) against both the 0.5.3 CPU solver and 0.5.3's own default on that
  host (its gpu component): G1 <= 3e-6. The GPU tolerance is wider because its measured margin is thin (2.67e-6 on the
  global-solve comparison during development). A window that runs out of device memory is solved again on the CPU.
The paths that make the solver fast must actually run: the indefinite-window detection and bordered solve (lattice_1q),
the block PCG (shielded_concentric) and the pool prefetch with every canonical frame's run kept (symmetric_c4).

Speed: on two layouts with a reliable gain, the best of 6 predictions with the fast solver must not be slower than the best
of 6 without it (blocks of 3 in the order without, with, with, without). The bound is loose on purpose (shared runners);
the measured ratio is printed.

Unit tests (no model): the arm switch, memo keys, the block PCG and its fallback, the bordered solve, the prefetch runs,
the window pool size, the GPU warm-up unwind and install / uninstall symmetry."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "capml" / "fastprior"
REF = json.loads((DATA / "reference.json").read_text(encoding="utf-8"))
MATS = np.load(DATA / "reference.npz")
LAYOUTS = sorted(REF["layouts"])
TOL_CPU, TOL_GPU = 1e-6, 3e-6
TOL_STORED = 1e-6 if (sys.platform == "darwin" and platform.machine() == "arm64") else 2e-3
SPEED_LAYOUTS = ["lattice_1q", "shielded_concentric"]
PATHS = {
    "lattice_1q": ("detect", "indef", "border"),
    "shielded_concentric": ("bpcg",),
    "symmetric_c4": ("p2_prefetched",),
}


def g1(A, B, floor=0.1) -> float:
    """max |B - A| / |A| over the entries |A| >= floor (fF)."""
    m = np.abs(A) >= floor
    return float((np.abs(B - A)[m] / np.abs(A[m])).max())


def _err(A, B, floor=0.1) -> str:
    m = np.abs(A) >= floor
    d = np.abs(B - A)[m]
    return f"G1 {g1(A, B, floor):.2e} (MAE {d.mean():.1e} fF, RMSE {np.sqrt((d * d).mean()):.1e} fF)"


def _cuda() -> bool:
    try:
        import torch

        return sys.platform.startswith("linux") and torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture(scope="module")
def qcap(released_capml_model):
    from squadds.ml.capacitance import CapacitancePredictor

    return CapacitancePredictor(released_capml_model("QCap"), threads=REF["threads"])


def _run(p, name, monkeypatch, fast: str, gpu: str = "0", repeats: int = 1, cuda0: bool = False, env=None):
    """QCap on one layout under a solver setting: a fresh prior stack, no cached priors or embedding before each repeat.
    cuda0: with fast "0", keep 0.5.3's gpu component where CUDA is present (its default there). Returns (matrix, installed
    fast arm, seconds per repeat, path counters, result)."""
    from squadds.ml.capacitance import predictor as PR
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    path = str(DATA / REF["layouts"][name])
    with monkeypatch.context() as m:
        m.setenv("TLSQ_PRIOR_FAST", fast)
        m.setenv("TLSQ_PRIOR_GPU", gpu)
        for k, v in (env or {}).items():
            m.setenv(k, v)
        if fast == "0" and not cuda0:
            m.setattr(fp, "_gpu_available", lambda: False)  # the 0.5.3 solver on the CPU
        A._teardown()
        times = []
        s0 = dict(fp.FAST_STATS)
        for _ in range(repeats):
            PR.clear_cache()
            t = time.perf_counter()
            r = p.predict(path, max_conductors=10**6)
            times.append(time.perf_counter() - t)
        C = np.asarray(r.matrix_fF, float)
        arm = fp.STATE["fast"]
        stats = {k: fp.FAST_STATS[k] - s0[k] for k in s0}
        A._teardown()
    return C, arm, times, stats, r


@pytest.mark.integration
@pytest.mark.parametrize("name", LAYOUTS)
def test_fast_prior_cpu(qcap, monkeypatch, name):
    from squadds.ml.capacitance._runtime import machine

    a, arm_a, _, _, ra = _run(qcap, name, monkeypatch, "0")
    i, arm_i, _, _, ri = _run(qcap, name, monkeypatch, "1")
    assert (arm_a, arm_i) == (None, "eB")
    assert (ra.prior_stack["solver"], ri.prior_stack["solver"]) == ("0.5.3", "eB")
    ref = MATS[name]
    print(
        f"fast prior parity {name} (N {len(a)}, {machine()}): eB vs 0.5.3 solver here {_err(a, i)}; "
        f"vs stored 0.5.3: 0.5.3 solver {_err(ref, a)}, eB {_err(ref, i)}"
    )
    assert g1(a, i) <= TOL_CPU, name
    assert a.shape == ref.shape and g1(ref, i) <= TOL_STORED and g1(ref, a) <= TOL_STORED, name


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(PATHS))
def test_fast_prior_paths_run(qcap, monkeypatch, name):
    """The fast paths run (windows in this process: TLSQ_PRIOR_WORKERS=1, no level or window workers) and keep 0.5.3's answer."""
    env = {"TLSQ_PRIOR_WORKERS": "1", "TLSQ_LEVEL_PROCS": "0", "TLSQ_WINDOW_PROCS": "0"}
    i, arm, _, st, _ = _run(qcap, name, monkeypatch, "1", env=env)
    a, _, _, _, _ = _run(qcap, name, monkeypatch, "0", env=env)
    print(f"fast prior paths {name}: { {k: v for k, v in st.items() if v} }")
    assert arm == "eB" and all(st[k] > 0 for k in PATHS[name]), st
    assert st["p2_dropped"] == 0 and st["p2_failed"] == 0 and st["bpcg_fallback"] == 0, st
    assert g1(a, i) <= TOL_CPU, name


@pytest.mark.integration
@pytest.mark.parametrize("name", SPEED_LAYOUTS)
def test_fast_prior_not_slower(qcap, monkeypatch, name):
    _run(qcap, name, monkeypatch, "1")  # compile / load the solver kernels once
    t, arms = {"0": [], "1": []}, {"0": set(), "1": set()}
    for fast in ("0", "1", "1", "0"):  # ABBA blocks of 3: a runner that drifts faster or slower favours neither solver
        _, arm, ts, _, _ = _run(qcap, name, monkeypatch, fast, repeats=3)
        t[fast] += ts
        arms[fast].add(arm)
    old, new = t["0"], t["1"]
    assert arms == {"0": {None}, "1": {"eB"}}
    print(
        f"fast prior speed {name} ({sys.platform}, {REF['threads']} threads): best of 6 {min(old):.2f} s -> {min(new):.2f} s, "
        f"{min(old) / min(new):.2f}x"
    )
    assert min(new) <= 1.0 * min(old), (name, old, new)


@pytest.mark.integration
@pytest.mark.skipif(not _cuda(), reason="the GPU solver needs CUDA on Linux")
@pytest.mark.parametrize("name", LAYOUTS)
def test_fast_prior_gpu(qcap, monkeypatch, name):
    """GPU solver (the Linux + CUDA default) vs 0.5.3 on the CPU (b) and 0.5.3's own default on this host (a, gpu component)."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy

    b, _, _, _, _ = _run(qcap, name, monkeypatch, "0")
    a, _, _, _, _ = _run(qcap, name, monkeypatch, "0", cuda0=True)
    ii, arm, _, st, r = _run(qcap, name, monkeypatch, "1", gpu="1")
    print(
        f"fast prior GPU {name}: vs 0.5.3 CUDA default {_err(a, ii)}; vs 0.5.3 CPU {_err(b, ii)}; windows on device "
        f"{st['gpu_windows']}, fallbacks {st['gpu_fallback']}"
    )
    assert arm == "g60LU" and r.prior_stack["solver"] == "g60LU" and proxy.DENSE_MAX == fp.FROZEN_DENSE_MAX
    assert st["gpu_fallback"] == 0
    assert g1(a, ii) <= TOL_GPU and g1(b, ii) <= TOL_GPU, name


@pytest.mark.integration
@pytest.mark.skipif(not _cuda(), reason="the GPU solver needs CUDA on Linux")
@pytest.mark.parametrize("name", ["k2", "lattice_9q"])
def test_fast_prior_gpu_out_of_memory(qcap, monkeypatch, name):
    """A device capped at 0.1% of its memory: windows that do not fit are solved again on the CPU, same answers."""
    import torch

    b, _, _, _, _ = _run(qcap, name, monkeypatch, "0")
    torch.cuda.set_per_process_memory_fraction(1e-3)
    try:
        ii, arm, _, st, _ = _run(qcap, name, monkeypatch, "1", gpu="1")
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    print(f"fast prior GPU out of memory {name}: fallbacks {st['gpu_fallback']}, vs 0.5.3 CPU {_err(b, ii)}")
    assert arm == "g60LU" and st["gpu_fallback"] > 0
    assert g1(b, ii) <= TOL_GPU, name


# ------------------------------------------------------------------------------------------------ unit tests (no model)


@pytest.fixture
def stack(monkeypatch):
    """The released QCap prior stack installed with the CPU solver (eB); torn down after."""
    pytest.importorskip("shapely")
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance.models import MANIFEST

    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    monkeypatch.delenv("TLSQ_PRIOR_WORKERS", raising=False)
    A._teardown()
    A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
    yield A
    A._teardown()


def _snapshot():
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core import priorv2
    from squadds.ml.capacitance._core._tlsq.embed import fastprior as F
    from squadds.ml.capacitance._core._tlsq.embed import fastprior_loc as FL
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    out = {}
    for n, m in {"F": F, "P": P, "FL": FL, "PV2": priorv2}.items():
        for k, v in vars(m).items():
            if callable(v) or k.isupper():
                out[(n, k)] = id(v) if callable(v) else repr(v)
    out["FAST"] = repr(sorted((k, v) for k, v in fp.FAST.items() if k != "gpu_error"))
    return out


def test_fast_prior_switch(monkeypatch):
    """TLSQ_PRIOR_FAST=0: 0.5.3; Linux with CUDA: the GPU solver unless TLSQ_PRIOR_GPU=0; otherwise the CPU solver."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    monkeypatch.setenv("TLSQ_PRIOR_FAST", "0")
    assert fp.fast_arm() is None
    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.delenv("TLSQ_PRIOR_GPU", raising=False)
    monkeypatch.setattr(fp, "_gpu_available", lambda: False)
    assert fp.fast_arm() == "eB"
    monkeypatch.setattr(fp, "_gpu_available", lambda: True)
    assert fp.fast_arm() == ("g60LU" if sys.platform.startswith("linux") else "eB")
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    assert fp.fast_arm() == "eB"


def test_install_uninstall_symmetric(monkeypatch):
    """Installing and removing the stack (fast, 0.5.3, fast) leaves every module attribute as it was."""
    pytest.importorskip("shapely")
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P
    from squadds.ml.capacitance.models import MANIFEST

    A._teardown()
    s0 = _snapshot()
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    for fast in ("1", "0", "1"):
        monkeypatch.setenv("TLSQ_PRIOR_FAST", fast)
        A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
        assert fp.STATE["fast"] == ("eB" if fast == "1" else None)
        if fast == "1":
            assert P.DENSE_MAX == fp.FROZEN_DENSE_MAX and "gpu" not in fp.status()["components"]
    A._teardown()
    s1 = _snapshot()
    assert [k for k in s0 if s0[k] != s1.get(k)] == []


def test_gpu_warmup_failure_unwinds(monkeypatch):
    """A GPU solver that fails to start unwinds in full and leaves the CPU solver; installing again does not stack patches."""
    pytest.importorskip("shapely")
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance.models import MANIFEST

    def boom():
        raise RuntimeError("CUDA error: simulated warm-up failure")

    A._teardown()
    s0 = _snapshot()
    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setattr(fp, "fast_arm", lambda: "g60LU")
    monkeypatch.setattr(fp, "_gpu_available", lambda: False)
    monkeypatch.setattr(fp, "_g_warm", boom)
    for threads in (2, 3):  # a second install (new key) must not wrap the first one's patches
        A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], threads)
        assert fp.STATE["fast"] == "eB" and fp.STATE["fast_note"].startswith("CUDA solver off")
        assert fp._P2["job"] is not fp._p2_lite_job and "lite_window" not in fp._FPREV
    A._teardown()
    assert [k for k, v in s0.items() if _snapshot().get(k) != v] == []


def test_memo_keys_every_conductor(stack):
    """Editing or reordering a middle conductor (same first and last objects, same count) is a new memo entry."""
    import shapely

    from squadds.ml.capacitance._core._tlsq.embed import fastprior as F

    G = shapely.box(-50, -50, 50, 50).difference(shapely.box(-40, -40, 40, 40))
    a, b, c, d = (shapely.box(x, -2, x + 4, 2) for x in (-30, -16, 0, 20))
    b2 = shapely.box(-6, -2, -2, 2)  # 2 um from c instead of 12
    for metals in ([G, a, b, c, d], [G, a, b2, c, d], [G, a, c, b, d]):
        assert F._gap_size(metals) == F._gap_size.__wrapped__(metals)
        assert F.gap_of(metals) == F.gap_of.__wrapped__(metals)
    assert F._gap_size([G, a, b, c, d])[0] != F._gap_size([G, a, b2, c, d])[0]
    for conds in ([a, b, c, d], [a, c, b, d]):
        assert np.array_equal(F.pocket_ids(G, conds), F.pocket_ids.__wrapped__(G, conds))
        o1 = [f[2] for f in F.canonical_frames(G, conds)]
        o2 = [f[2] for f in F.canonical_frames.__wrapped__(G, conds)]
        assert len(o1) == len(o2) and all(np.array_equal(x, y) for x, y in zip(o1, o2))


def _panels(n_side=24, h=1.0):
    """Three metals side by side meshed into h x h panels (n_side x n_side panels in all)."""
    x, y = np.meshgrid(np.arange(n_side) * 1.5 * h, np.arange(n_side) * h)
    c = np.c_[x.ravel(), y.ravel()]
    wh = np.full_like(c, h)
    o = np.minimum((c[:, 0] // (n_side * 1.5 * h / 3)).astype(int), 2)
    return c, wh, o


def test_block_pcg_matches_dense(stack):
    """The block PCG (H-matrix windows) against the dense solve of the same panels."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    c, wh, o = _panels()
    s0 = fp.FAST_STATS["bpcg"]
    Q = fp.block_pcg(c, wh, o, 3, 11.45, np.arange(3))
    A_ = P._assemble(c, wh, P.rect_self(wh[:, 0], wh[:, 1]), 11.45, P.rect_potential)
    Qd = np.linalg.solve(np.tril(A_) + np.tril(A_, -1).T, (o[:, None] == np.arange(3)).astype(float))
    R, Rd = (np.stack([q[o == m].sum(0) for m in range(3)]) for q in (Q, Qd))
    assert fp.FAST_STATS["bpcg"] == s0 + 1
    assert np.abs(R - Rd).max() <= 1e-6 * np.abs(Rd).max()


def test_block_pcg_failure_falls_back(stack, monkeypatch):
    """A block PCG that fails (no convergence, stall) gives the window to the 0.5.3 PCG: same answer, not a rejected attempt."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    def fail(*a, **k):
        raise np.linalg.LinAlgError("block PCG: simulated stall")

    c, wh, o = _panels()
    monkeypatch.setattr(fp, "block_pcg", fail)
    monkeypatch.setattr(P, "DENSE_MAX", 100)
    s0 = fp.FAST_STATS["bpcg_fallback"]
    Q = P.mom_solve_fast(c, wh, o, 3, 11.45)
    assert fp.FAST_STATS["bpcg_fallback"] == s0 + 1
    assert np.array_equal(Q, fp._FPREV["mom_fast"](c, wh, o, 3, 11.45, None))


def test_border_solve_indefinite():
    """The bordered solve (float32 Cholesky outside S, float64 Schur block on S, refinement) of an indefinite system."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    rng = np.random.default_rng(1)
    n = 400
    X = rng.standard_normal((n, n))
    M = X @ X.T / n + np.eye(n)
    S = np.arange(180, 200)
    M[np.ix_(S, S)] -= 6 * np.eye(len(S))  # indefinite on S only: the panels outside S stay positive definite
    assert np.linalg.eigvalsh(M)[0] < 0
    B = rng.standard_normal((n, 3))
    want = np.linalg.solve(M, B)
    s0 = fp.FAST_STATS["border"]
    got = fp.border_solve(np.asfortranarray(M), B, S)
    assert fp.FAST_STATS["border"] == s0 + 1
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()


def _fake_job(k):
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    L = fp.F._LITE
    if k == 1 and L["h"] == L["gap"] / 1.5:
        raise RuntimeError("window 1 failed")
    return (k, L["h"])


def test_prefetch_runs(stack, monkeypatch):
    """A failed window ends its run; runs are matched on the whole plan (substrate, fill, ppg ...); the request's end drops
    every run."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    F = fp.F
    L = dict(
        G=object(),
        conds=[object(), object()],
        gap=1.0,
        R_g=3.0,
        margin=1.0,
        budget=1e4,
        eps_r=11.45,
        fill_um=1.0,
        levels=(),
        cores=[[1], [2]],
        h=1.0 / 1.5,
    )
    monkeypatch.setattr(F, "_LITE", dict(L))
    monkeypatch.setitem(fp._P2, "job", _fake_job)
    with fp.levels((1.5, 3.0)):
        assert F._lite_job(0) == (0, L["h"])
        s0 = fp.FAST_STATS["p2_failed"]
        with pytest.raises(RuntimeError, match="window 1 failed"):
            F._lite_job(1)
        assert fp.FAST_STATS["p2_failed"] == s0 + 1 and not fp._P2.get("runs")
        assert F._lite_job(0) == (0, L["h"])  # a new run
        assert len(fp._P2["runs"]) == 1
    assert not fp._P2["runs"]
    base = fp._plan_key(L)
    for k, v in (("eps_r", 4.0), ("fill_um", 2.0), ("conds", [L["conds"][0], object()])):
        assert fp._plan_key(dict(L, **{k: v})) != base
    monkeypatch.setattr(F, "LITE_WINDOW_PPG", [7.0])
    assert fp._plan_key(L) != base


def test_pool_workers(monkeypatch):
    """TLSQ_PRIOR_WORKERS sets the window pool (1: none, windows in this process)."""
    pytest.importorskip("shapely")
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance.models import MANIFEST

    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    try:
        for w, want in (("1", 1), ("3", 3), (None, 2)):
            if w is None:
                monkeypatch.delenv("TLSQ_PRIOR_WORKERS", raising=False)
            else:
                monkeypatch.setenv("TLSQ_PRIOR_WORKERS", w)
            A._teardown()
            A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
            assert fp._pool_size(8) == want
    finally:
        A._teardown()
