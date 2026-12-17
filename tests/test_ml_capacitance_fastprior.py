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

Unit tests (no model): the arm switch, memo keys, the block PCG, its iteration cap and fallback (tried once), the bordered
solve, the prefetch runs and their request order, the window pool size and its memory cap, a pool that cannot start or
breaks (windows in this process), Ctrl-C in serial windows, the workers' dense size, no pool in daemonic processes, the
GPU warm-up unwind (to the exact CPU solver), the GPU guard (out of memory, a sticky CUDA error; torch stand-ins), the
device Cholesky failure, the GPU lock file and its per-device key, the GPU window memo, install / uninstall symmetry and
the numba threads of the BLAS-calling kernel."""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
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
    slack = 1.1 if os.environ.get("CI") else 1.0  # shared CI runners: 0.93-1.65x on the same commit
    assert min(new) <= slack * min(old), (name, old, new)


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
    for off in ("false", "No", " OFF "):
        monkeypatch.setenv("TLSQ_PRIOR_GPU", off)
        assert fp.fast_arm() == "eB"
        monkeypatch.setenv("TLSQ_PRIOR_FAST", off)
        assert fp.fast_arm() is None
        monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")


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
    monkeypatch.setitem(fp._GPU, "dead", False)
    for threads in (2, 3):  # a second install (new key) must not wrap the first one's patches
        A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], threads)
        assert fp.STATE["fast"] == "eB" and fp.STATE["fast_note"].startswith("CUDA solver off") and fp._GPU["dead"]
        assert fp._P2["job"] is not fp._p2_lite_job and "lite_window" not in fp._FPREV
    A._teardown()
    assert [k for k, v in s0.items() if _snapshot().get(k) != v] == []


def test_gpu_warmup_failure_cpu_solver(monkeypatch):
    """Linux + CUDA (0.5.3's gpu component on) whose GPU solver fails to start: exactly the CPU solver, with the frozen dense
    size and the CPU assembly, not 0.5.3's gpu component under it."""
    pytest.importorskip("shapely")
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P
    from squadds.ml.capacitance.models import MANIFEST

    def boom():
        raise RuntimeError("CUDA error: simulated warm-up failure")

    A._teardown()
    s0 = _snapshot()
    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setattr(fp, "fast_arm", lambda: "g60LU")
    monkeypatch.setattr(fp, "_gpu_available", lambda: True)
    monkeypatch.setattr(fp, "_g_warm", boom)
    monkeypatch.setitem(fp._GPU, "dead", False)
    try:
        A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
        assert fp.STATE["fast"] == "eB" and fp.STATE["fast_note"].startswith("CUDA solver off")
        assert P.DENSE_MAX == fp.FROZEN_DENSE_MAX and P._assemble is fp._ORIG["assemble"]
        assert not fp.STATE["gpu"] and "gpu" not in fp.status()["components"]
    finally:
        A._teardown()
    assert [k for k, v in s0.items() if _snapshot().get(k) != v] == []


def test_gpu_lock_file_unwritable(monkeypatch, tmp_path):
    """The lock file is per user; one that cannot be opened (read-only, another user's) means no lock, not a failed window."""
    pytest.importorskip("fcntl")
    pytest.importorskip("torch")
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    if os.geteuid() == 0:
        pytest.skip("root opens read-only files")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(fp.FAST, "dev", "cuda:0")
    for k, v in dict(fd=None, pid=0, held=False).items():
        monkeypatch.setitem(fp._GPU, k, v)
    import torch

    path = Path(fp._glock_path(fp._gpu_key(torch, 0)))
    assert path.parent == tmp_path and str(os.getuid()) in path.name
    path.touch()
    path.chmod(0o444)
    fp._glock()
    assert fp._GPU["held"] and fp._GPU["fd"] is None
    fp._gunlock()
    assert not fp._GPU["held"]
    path.chmod(0o644)
    fp._GPU["pid"] = 0
    fp._glock()
    try:
        assert fp._GPU["held"] and fp._GPU["fd"] is not None
    finally:
        fp._gunlock()
        fp._GPU["fd"].close()


def test_gpu_window_memo_scoped(stack, monkeypatch):
    """The GPU arm's prepared window is served only to its own job and layout: an interrupted job leaves nothing behind, and
    another layout with the same core indices builds its own window."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    F = fp.F

    def boom(k):
        raise KeyboardInterrupt

    monkeypatch.setattr(F, "_LITE", dict(G=object(), conds=[object(), object()], cores=[[0, 1]]))
    monkeypatch.setitem(fp._FPREV, "lite_window", lambda G, conds, core, *a, **k: ("built", G))
    monkeypatch.setitem(fp._FPREV, "lite_job", boom)
    with pytest.raises(KeyboardInterrupt):
        fp._g_primed_job(0, ["metals A"], "halo A", (1.0,), ("c A", "wh A"), (np.zeros(0), np.zeros(0)))
    assert not (fp._MEMO_WIN or fp._MEMO_MESH or fp._NEAR) and fp._CUR[0] is None
    G_b, seen = object(), {}

    def job(k):
        L = F._LITE
        seen["a"] = fp._g_lite_window(L["G"], L["conds"], L["cores"][k])
        seen["b"] = fp._g_lite_window(G_b, [object(), object()], L["cores"][k])
        seen["c"] = fp._g_lite_window(L["G"], list(reversed(L["conds"])), L["cores"][k])
        return "out"

    metals = ["metals A"]
    monkeypatch.setitem(fp._FPREV, "lite_job", job)
    assert fp._g_primed_job(0, metals, "halo A", (1.0,), ("mesh A",)) == "out"
    assert seen["a"] == (metals, "halo A") and seen["b"] == ("built", G_b) and seen["c"] == ("built", F._LITE["G"])
    assert not fp._MEMO_WIN and not fp._MEMO_MESH
    fp._MEMO_WIN[(0,)] = fp._MEMO_MESH[0] = fp._NEAR[0] = 1
    fp._g_drop()
    assert not (fp._MEMO_WIN or fp._MEMO_MESH or fp._NEAR)


def _plain_job(k):
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    return k, fp.F._LITE["h"]


def _daemon_windows(_):
    """In a daemonic pool worker: install the stack here, then run a 12-conductor plan's windows with a pool of 2."""
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance.models import MANIFEST

    A._teardown()
    A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
    try:
        F = fp.F
        F._LITE = dict(
            G=object(),
            conds=[object() for _ in range(12)],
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
        fp.FAST["pool_workers"] = 2
        fp._P2["job"] = _plain_job
        with fp.levels((1.5,)):
            cpu = [F._lite_job(k) for k in range(2)]
        fp._FPREV["lite_job"] = _plain_job
        gpu = fp._g_lite_job(0)
        return cpu, gpu
    finally:
        A._teardown()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the window pools fork on Linux only")
def test_no_window_pool_in_daemon(monkeypatch):
    """A daemonic process (a multiprocessing.Pool worker) cannot have children: its windows run in that process."""
    pytest.importorskip("shapely")
    import multiprocessing as mp

    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    monkeypatch.delenv("TLSQ_PRIOR_WORKERS", raising=False)
    with mp.get_context("fork").Pool(1) as pool:
        cpu, gpu = pool.map(_daemon_windows, [0])[0]
    assert cpu == [(0, 1.0 / 1.5), (1, 1.0 / 1.5)] and gpu == (0, 1.0 / 1.5)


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


def test_block_pcg_iteration_cap(stack, monkeypatch):
    """Block PCG stops at 0.5.3's PCG iteration limit (HMAT maxit); a window that needs more goes to the 0.5.3 PCG, which
    rejects it as 0.5.3 does."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    c, wh, o = _panels()
    monkeypatch.setitem(P.HMAT, "maxit", 2)
    monkeypatch.setattr(P, "DENSE_MAX", 100)
    s0 = fp.FAST_STATS["bpcg_fallback"]
    with pytest.raises(np.linalg.LinAlgError):
        P.mom_solve_fast(c, wh, o, 3, 11.45)
    assert fp.FAST_STATS["bpcg_fallback"] == s0 + 1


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
    monkeypatch.setattr(fp, "_avail_bytes", lambda: None)
    try:
        for w, want in (("1", 1), ("3", 3), (None, 2)):
            if w is None:
                monkeypatch.delenv("TLSQ_PRIOR_WORKERS", raising=False)
            else:
                monkeypatch.setenv("TLSQ_PRIOR_WORKERS", w)
            A._teardown()
            A.set_prior_stack(MANIFEST["prior_stacks"]["corrected"], 2)
            assert fp._pool_size(8) == want
        assert not fp._can_fork(4, 11) and not fp._can_fork(1, 40)  # fewer than 12 conductors, or one worker: no pool
        assert fp._can_fork(4, 12) == sys.platform.startswith("linux")
    finally:
        A._teardown()


def test_pool_memory_cap(monkeypatch):
    """The window pool takes no more workers than the free memory holds at one largest dense window each (1: no pool)."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    one = 20 * fp._cpu_dense_max() ** 2
    monkeypatch.setitem(fp.STATE, "cpus", 16)
    monkeypatch.setitem(fp.FAST, "pool_workers", None)
    for avail, want in ((None, 8), (100 * one, 8), (int(2.5 * one), 2), (one // 2, 1), (-1, 1)):
        monkeypatch.setattr(fp, "_avail_bytes", lambda a=avail: a)
        assert fp._pool_size(8) == want
    assert not fp._can_fork(1, 40)
    monkeypatch.undo()
    a = fp._avail_bytes()
    assert a is None or isinstance(a, int)
    if not sys.platform.startswith("linux"):
        assert a is None


def _lite_plan(n_conds=12, h=1.0 / 1.5):
    return dict(
        G=object(),
        conds=[object() for _ in range(n_conds)],
        gap=1.0,
        R_g=3.0,
        margin=1.0,
        budget=1e4,
        eps_r=11.45,
        fill_um=1.0,
        levels=(),
        cores=[[1], [2]],
        h=h,
    )


@pytest.mark.parametrize("what", ["fork fails", "worker killed"])
def test_window_pool_failure_in_process(stack, monkeypatch, what):
    """A window pool that cannot start (fork refused: no memory) or breaks (a worker killed) solves the windows in this
    process, as without a pool (both the CPU solver's pool and the GPU solver's meshing pool)."""
    import concurrent.futures as cf
    import multiprocessing
    from concurrent.futures.process import BrokenProcessPool

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    F = fp.F

    class Ex:
        def __init__(self, *a, **k):
            if what == "fork fails":
                raise OSError(12, "Cannot allocate memory")

        def submit(self, fn, *a):
            f = cf.Future()
            f.set_exception(BrokenProcessPool("A process in the process pool was terminated abruptly"))
            return f

        def shutdown(self, *a, **k):
            pass

    monkeypatch.setattr(cf, "ProcessPoolExecutor", Ex)
    monkeypatch.setattr(multiprocessing, "get_context", lambda *a: None)
    monkeypatch.setattr(fp, "_can_fork", lambda nw, n: True)
    monkeypatch.setitem(fp.FAST, "pool_workers", 2)
    monkeypatch.setattr(F, "_LITE", _lite_plan())
    monkeypatch.setitem(fp._P2, "job", lambda k: (k, "here"))
    s0 = fp.FAST_STATS["pool_fallback"]
    with fp.levels((1.5,)):
        assert [F._lite_job(k) for k in range(2)] == [(0, "here"), (1, "here")]
    assert fp.FAST_STATS["pool_fallback"] == s0 + 1 and not fp._P2["runs"]
    monkeypatch.setitem(fp._FPREV, "lite_job", lambda k: (k, "here"))
    assert [fp._g_lite_job(k) for k in range(2)] == [(0, "here"), (1, "here")]
    assert fp.FAST_STATS["pool_fallback"] == s0 + 2 and not fp._RUN


def test_prefetch_request_order(stack, monkeypatch):
    """The pool prefetches only the levels the request solves after the current one: each level's windows run once, in
    either order."""
    import collections

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    F = fp.F
    calls = collections.Counter()

    def job(k):
        L = F._LITE
        calls[round(L["gap"] / L["h"], 3)] += 1
        return k, L["h"]

    monkeypatch.setitem(fp._P2, "job", job)
    base = _lite_plan(2)
    for order in ((1.5, 3.0), (3.0, 1.5), (3.0,)):
        calls.clear()
        with fp.levels(order):
            for p in order:
                monkeypatch.setattr(F, "_LITE", dict(base, h=1.0 / p))
                assert [F._lite_job(k) for k in range(2)] == [(0, 1.0 / p), (1, 1.0 / p)]
        assert dict(calls) == {p: 2 for p in order}


def test_serial_windows_interrupt():
    """Ctrl-C in a window run in this process propagates at once (no later window runs)."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    ran = []

    def job(k):
        ran.append(k)
        if k == 0:
            raise KeyboardInterrupt

    ex = fp._SerialEx()
    with pytest.raises(KeyboardInterrupt):
        [ex.submit(job, k) for k in range(3)]
    assert ran == [0]
    assert isinstance(ex.submit(lambda: 1 / 0).exception(), ZeroDivisionError)


def test_block_pcg_failure_runs_once(stack, monkeypatch):
    """A failing block PCG on an H-matrix window (the prior v2 solve) is tried once, then the 0.5.3 PCG."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise np.linalg.LinAlgError("block PCG: simulated stall")

    c, wh, o = _panels()
    monkeypatch.setattr(fp, "block_pcg", fail)
    monkeypatch.setattr(P, "DENSE_MAX", 100)
    s0 = fp.FAST_STATS["bpcg_fallback"]
    cols = np.arange(3)
    R = fp._pv2_solve(c, wh, o, [None] * 3, cols, 11.45, False)
    assert len(calls) == 1 and fp.FAST_STATS["bpcg_fallback"] == s0 + 1
    Q = fp._FPREV["mom_fast"](c, wh, o, 3, 11.45)[:, cols]
    assert np.array_equal(R, np.stack([Q[o == a].sum(0) for a in range(3)], 1))


def test_child_dense_max(stack, monkeypatch):
    """Pool workers keep the CPU path's dense size (TLSQ_MOM_DENSE_MAX honoured, as 0.5.3), so pooled == in process."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    monkeypatch.setattr(P, "DENSE_MAX", P.DENSE_MAX)
    monkeypatch.setattr(fp, "_FAST_MAIN", list(fp._FAST_MAIN))
    monkeypatch.setattr(fp, "_CHILD", list(fp._CHILD))
    monkeypatch.setitem(fp.STATE, "gpu", fp.STATE["gpu"])
    monkeypatch.setattr(fp, "_set_threads", lambda n: None)
    old = fp._ORIG["dense_max"]  # (not monkeypatched: the stack's teardown clears _ORIG first)
    fp._ORIG["dense_max"] = 9000
    try:
        fp._fast_child_init()
    finally:
        fp._ORIG["dense_max"] = old
    assert P.DENSE_MAX == 9000


@pytest.fixture
def fake_cuda(monkeypatch):
    """torch and fcntl stand-ins for the GPU guard (no CUDA needed): empty_cache raises while state['sticky']."""
    import types

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    state = dict(sticky=False, empty=0)

    class OOM(RuntimeError):
        pass

    def empty_cache():
        state["empty"] += 1
        if state["sticky"]:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    torch = types.SimpleNamespace(
        OutOfMemoryError=OOM, cuda=types.SimpleNamespace(OutOfMemoryError=OOM, empty_cache=empty_cache)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(flock=lambda *a: None, LOCK_EX=2, LOCK_UN=8))
    monkeypatch.setattr(fp, "_fmain", lambda: True)
    for k, v in dict(off=False, inside=False, held=False, fd=None, dead=False).items():
        monkeypatch.setitem(fp._GPU, k, v)
    # a small device: the attempts still follow 0.5.3's CUDA default (60,000 panels)
    monkeypatch.setitem(fp.FAST, "x_max", 20000)
    monkeypatch.setitem(fp.FAST, "gpu_error", None)
    monkeypatch.setitem(fp.STATE, "fast_note", None)
    state.update(torch=torch, OOM=OOM)
    return state


def test_gpu_guard_out_of_memory(stack, fake_cuda, monkeypatch):
    """Out of device memory (or a window larger than the device holds): the window again on the CPU path, the lock
    released, the device still on for the next window."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    cpu = P.DENSE_MAX
    seen = []

    def fn():
        seen.append((fp._GPU["off"], P.DENSE_MAX))
        if not fp._GPU["off"]:
            fp._GPU["held"] = True
            raise fake_cuda["OOM"]("CUDA out of memory")
        return "cpu"

    s0 = dict(fp.FAST_STATS)
    assert fp._gpu_guard(fn)() == "cpu"
    assert seen == [(False, fp.CFG["gpu_dense_max"]), (True, cpu)]
    assert not fp._GPU["held"] and not fp._GPU["dead"] and P.DENSE_MAX == cpu
    assert fp.FAST_STATS["gpu_fallback"] == s0["gpu_fallback"] + 1 and fp.FAST_STATS["gpu_off"] == s0["gpu_off"]

    def bad():
        raise ValueError("bad window")

    with pytest.raises(ValueError):  # not a device error: raised, no CPU retry
        fp._gpu_guard(bad)()
    fp._GPU["inside"] = True
    with pytest.raises(fp._NoRoom):  # larger than the device holds: the CPU path for the whole window
        fp._g_assemble(np.zeros((25000, 2)), np.ones((25000, 2)), None, 11.45, None)
    assert fp._gpu_oom(fp._NoRoom("x")) and not fp._GPU["held"]


def test_gpu_guard_sticky_error(stack, fake_cuda, monkeypatch):
    """A sticky CUDA error (empty_cache raises too): the lock is released, the window solved on the CPU path, and the device
    off for the rest of the process (CPU path, CPU dense size; a new install picks the CPU solver)."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core._tlsq.embed import proxy as P

    cpu = P.DENSE_MAX
    seen = []

    def fn():
        seen.append((fp._GPU["off"], fp._GPU["inside"], P.DENSE_MAX))
        if not fp._GPU["off"] and fp._GPU["inside"]:
            fp._GPU["held"] = True
            fake_cuda["sticky"] = True
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return "cpu"

    assert fp._gpu_guard(fn)() == "cpu"
    assert fake_cuda["empty"] >= 1 and not fp._GPU["held"] and fp._GPU["dead"]
    assert fp.STATE["fast_note"].startswith("CUDA solver off")
    assert fp._gpu_guard(fn)() == "cpu"
    assert seen == [(False, True, fp.CFG["gpu_dense_max"]), (True, True, cpu), (False, False, cpu)]
    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.delenv("TLSQ_PRIOR_GPU", raising=False)
    monkeypatch.setattr(fp, "_gpu_available", lambda: True)
    assert fp.fast_arm() == "eB"


def test_gpu_not_positive_definite_frees(fake_cuda, monkeypatch):
    """A device Cholesky that fails: the all-RHS solve frees the matrix and the lock before the re-mesh; the windowed solve
    keeps it for the LU."""
    import types

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    T = fake_cuda["torch"]
    T.as_tensor, T.float64 = (lambda x, **k: x), None
    T.linalg = types.SimpleNamespace(cholesky_ex=lambda t: (object(), 1))
    T.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(preferred_linalg_library=lambda *a: "default"))
    for free in (False, True):
        fp._GPU["held"] = True
        A = fp._GDev(types.SimpleNamespace(device="cpu"), 4)
        with pytest.raises(np.linalg.LinAlgError):
            (fp._g_chol_solve if free else fp.gpu_solve)(A, np.ones((4, 1)))
        assert (A.t is None) == free and fp._GPU["held"] != free


def test_gpu_large_indefinite_refines(fake_cuda, monkeypatch):
    """A device Cholesky that fails above 12,000 panels raises (the window is refined, as 0.5.3's GPU solve) and frees the
    matrix and the lock; at 12,000 or fewer the window is solved by the LU."""
    import types

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    T = fake_cuda["torch"]
    T.as_tensor, T.float64 = (lambda x, **k: x), None
    T.linalg = types.SimpleNamespace(cholesky_ex=lambda t: (object(), 1))
    T.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(preferred_linalg_library=lambda *a: "default"))
    monkeypatch.setattr(fp, "indef_solve", lambda A, B: "lu")
    for n in (fp.FROZEN_DENSE_MAX + 1, fp.FROZEN_DENSE_MAX):
        fp._GPU["held"] = True
        A = fp._GDev(types.SimpleNamespace(device="cpu"), n)
        if n > fp.FROZEN_DENSE_MAX:
            with pytest.raises(np.linalg.LinAlgError):
                fp._g_sym_solve(A, np.ones((4, 1)))
            assert A.t is None and not fp._GPU["held"]
        else:
            assert fp._g_sym_solve(A, np.ones((4, 1))) == "lu"


def test_gpu_lock_bounded_and_not_inherited(monkeypatch, tmp_path):
    """A GPU lock held elsewhere past FAST['lock_wait'] lets the window go ahead without it (counted); a forked child
    closes its copy of the lock file, so a worker that outlives its parent never holds the device lock."""
    fcntl = pytest.importorskip("fcntl")
    torch = pytest.importorskip("torch")
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(fp.FAST, "dev", "cuda:0")
    monkeypatch.setitem(fp.FAST, "lock_wait", 0.3)
    for k, v in dict(fd=None, pid=0, held=False).items():
        monkeypatch.setitem(fp._GPU, k, v)
    other = open(fp._glock_path(fp._gpu_key(torch, 0)), "a")
    fcntl.flock(other, fcntl.LOCK_EX)
    s0 = fp.FAST_STATS["gpu_nolock"]
    t = time.perf_counter()
    fp._glock()
    assert fp._GPU["held"] and 0.3 <= time.perf_counter() - t < 10 and fp.FAST_STATS["gpu_nolock"] == s0 + 1
    fp._gunlock()
    fcntl.flock(other, fcntl.LOCK_UN)
    try:
        fp._glock()
        assert fp._GPU["held"] and fp.FAST_STATS["gpu_nolock"] == s0 + 1
        if sys.platform.startswith("linux"):  # where the fast solver forks workers
            no = fp._GPU["fd"].fileno()
            pid = os.fork()
            if pid == 0:
                ok = fp._GPU["fd"] is None and not fp._GPU["held"] and fp._GPU["pid"] == 0
                try:
                    os.fstat(no)
                    ok = False
                except OSError:
                    pass
                os._exit(0 if ok else 1)
            assert os.waitpid(pid, 0)[1] == 0
            with pytest.raises(BlockingIOError):  # the parent still holds the lock
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        fp._gunlock()
        fp._GPU["fd"].close()
        other.close()


@pytest.mark.parametrize("v", [2, 1])
def test_avail_bytes_nested_cgroup(monkeypatch, v):
    """Free memory under a limit set on an ancestor cgroup (a Slurm job's limit above the task's own cgroup), v2 and v1."""
    import io

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    gib = 1 << 30
    leaf = "/system.slice/slurmstepd.scope/job_1/step_0/user/task_0"
    if v == 2:
        root, lim, use, line, none = "/sys/fs/cgroup", "memory.max", "memory.current", f"0::{leaf}", "max"
    else:
        root, lim, use, line = (
            "/sys/fs/cgroup/memory",
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
            f"5:memory:{leaf}",
        )
        none = "9223372036854771712"
    job = root + "/system.slice/slurmstepd.scope/job_1"
    fs = {
        "/proc/meminfo": f"MemAvailable: {200 * gib // 1024} kB\n",
        "/proc/self/cgroup": line + "\n",
        f"{root}{leaf}/{lim}": none + "\n",
        f"{root}{leaf}/{use}": f"{gib}\n",
        f"{job}/{lim}": f"{8 * gib}\n",
        f"{job}/{use}": f"{gib}\n",
    }

    def fake_open(p, *a, **k):
        p = p.replace("\\", "/")  # os.path.join on Windows
        if p in fs:
            return io.StringIO(fs[p])
        raise FileNotFoundError(p)

    monkeypatch.setattr(fp, "open", fake_open, raising=False)
    assert fp._avail_bytes() == 7 * gib


def test_fork_threads(monkeypatch):
    """Forked workers keep CPUs // workers BLAS threads only when every loaded BLAS is fork-safe; else one thread each."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    blas = dict(user_api="blas", internal_api="openblas")
    for info, want in (
        ([dict(blas, threading_layer="pthreads")], 4),
        ([dict(blas, threading_layer="openmp")], 1),
        ([dict(blas, internal_api="mkl", threading_layer="gnu")], 1),
        ([dict(blas, internal_api="mkl", threading_layer="intel"), dict(user_api="openmp", internal_api="openmp")], 4),
        ([dict(blas, threading_layer="pthreads"), dict(blas, threading_layer="openmp")], 1),
        ([], 1),
    ):
        monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda i=info: i)
        assert fp._fork_threads(4) == want
    assert fp._fork_threads(1) == 1


def test_blas_safe_threads(monkeypatch):
    """The H-matrix apply kernel calls BLAS from every numba thread: it runs on at most the smallest compiled MAX_THREADS of
    the loaded OpenBLAS copies (more callers overflowed OpenBLAS's buffer table and segfaulted at 72 threads on a GH200),
    unchanged at or below the cap and without OpenBLAS, and the thread count is restored afterwards."""
    import ctypes
    import types

    threadpoolctl = pytest.importorskip("threadpoolctl")
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    cfg = {
        "/scipy.so": (
            "scipy_openblas_get_config",
            b"OpenBLAS 0.3.31.dev DYNAMIC_ARCH NO_AFFINITY neoversev2 MAX_THREADS=64",
        ),
        "/numpy.so": ("scipy_openblas_get_config64_", b"OpenBLAS 0.3.34 USE64BITINT DYNAMIC_ARCH MAX_THREADS=128"),
        "/old.so": ("openblas_get_config", b"OpenBLAS 0.3.10 NO_AFFINITY"),
    }

    def cdll(path):
        name, text = cfg[path]
        return types.SimpleNamespace(**{name: lambda: text})

    info = [dict(internal_api="openblas", filepath=p) for p in cfg] + [dict(internal_api="openmp", filepath="/gomp.so")]
    monkeypatch.setattr(threadpoolctl, "threadpool_info", lambda: info)
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    n, calls = [72], []

    def set_n(k):
        calls.append(k)
        n[0] = k

    monkeypatch.setattr(fp, "nb", types.SimpleNamespace(get_num_threads=lambda: n[0], set_num_threads=set_n))
    fp._openblas_max_threads.cache_clear()
    try:
        assert fp._openblas_max_threads() == 64
        with fp._blas_safe_threads():
            assert n[0] == 64
        assert n[0] == 72
        with pytest.raises(RuntimeError), fp._blas_safe_threads():
            raise RuntimeError
        assert n[0] == 72 and calls == [64, 72, 64, 72]
        n[0] = 64
        with fp._blas_safe_threads():
            assert n[0] == 64
        info[:] = info[-1:]  # no OpenBLAS (e.g. Accelerate, MKL): no cap
        fp._openblas_max_threads.cache_clear()
        n[0] = 72
        with fp._blas_safe_threads():
            assert n[0] == 72
        assert calls == [64, 72, 64, 72]
    finally:
        fp._openblas_max_threads.cache_clear()


def test_gpu_lock_per_device():
    """The GPU lock is keyed by the device UUID (else its index): processes on different GPUs do not wait for each other."""
    import types

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    def torch_with(uuid):
        def props(i):
            if uuid is None:
                raise AttributeError("uuid")
            return types.SimpleNamespace(uuid=uuid)

        return types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=props))

    a = fp._gpu_key(torch_with("GPU-1a2b/3c"), 0)
    b = fp._gpu_key(torch_with("GPU-9f8e"), 0)
    assert a == "GPU-1a2b3c" and a != b and fp._gpu_key(torch_with(None), 1) == "1"
    if hasattr(os, "getuid"):  # the lock exists where fcntl does (Linux)
        assert fp._glock_path(a) != fp._glock_path(b)


def test_solver_name(monkeypatch):
    """The result's solver is the one that ran: the fast arm, the certified (Ritz) solver, or 0.5.3."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp
    from squadds.ml.capacitance._core import paper

    for fast, comps, want in (
        ("eB", ("fv",), "eB"),
        (None, ("fv", "compiled", "ritz"), "certified"),
        (None, ("fv",), "0.5.3"),
        ("g60LU", ("fv",), "g60LU"),
    ):
        monkeypatch.setitem(fp.STATE, "fast", fast)
        monkeypatch.setitem(fp.STATE, "components", comps)
        assert paper._solver() == want
    monkeypatch.setitem(fp._GPU, "dead", "CUDA solver off (test)")  # the request in which the GPU failed
    assert paper._solver() == "g60LU->cpu"


def test_spawn_after_cuda_error(monkeypatch):
    """Workers spawned after a CUDA error turned the GPU solver off start with TLSQ_PRIOR_GPU=0 (no GPU retry there)."""
    from squadds.ml.capacitance._core import _spawn
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    for dead, env in ((False, {}), ("CUDA solver off (test)", {"TLSQ_PRIOR_GPU": "0"})):
        monkeypatch.setitem(fp._GPU, "dead", dead)
        assert f"os.environ.update({env!r})" in _spawn.boot(len, [])[1][0]


def test_gpu_off_rest_on_workers(stack, monkeypatch):
    """The device turned off during a level: that level's other windows go to new meshing workers (forked after, so they
    solve every window by the CPU path), not one by one in this process."""
    import concurrent.futures as cf
    import multiprocessing

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    runs = []

    class Ex(fp._SerialEx):
        def __init__(self, *a, **k):
            runs.append([])

        def submit(self, fn, *a):
            runs[-1].append(a[0])
            return super().submit(fn, *a)

    monkeypatch.setattr(cf, "ProcessPoolExecutor", Ex)
    monkeypatch.setattr(multiprocessing, "get_context", lambda *a: None)
    monkeypatch.setattr(fp, "_can_fork", lambda nw, n: True)
    monkeypatch.setattr(fp, "_prep", lambda j: ("done", j, (j, bool(fp._GPU["dead"]))))
    monkeypatch.setattr(fp.F, "_LITE", dict(_lite_plan(), cores=[[1], [2], [3], [4]]))
    monkeypatch.setitem(fp._GPU, "dead", False)
    try:
        out = [fp._g_lite_job(0), fp._g_lite_job(1)]
        fp._GPU["dead"] = "CUDA solver off (test)"
        out += [fp._g_lite_job(2), fp._g_lite_job(3)]
    finally:
        fp._g_drop()
    assert runs == [[0, 1, 2, 3], [2, 3]]
    assert out == [(0, False), (1, False), (2, True), (3, True)]


def test_gunlock_keeps_small_device_cache(fake_cuda, monkeypatch):
    """The lock is released after every window. During a level on the meshing pool the device cache is freed only above an
    eighth of the device, after a CUDA error (force) and at the end of the level; without a pool run (batch workers, small
    layouts) it is freed after every window."""
    import types

    from squadds.ml.capacitance._core import fastprior_pkg as fp

    cuda = fake_cuda["torch"].cuda
    total, reserved = 96 << 30, [1 << 30]
    cuda.memory_reserved = lambda dev: reserved[0]
    cuda.get_device_properties = lambda dev: types.SimpleNamespace(total_memory=total)
    cuda.is_initialized = lambda: True
    fake_cuda["torch"].device = lambda d: d
    monkeypatch.setitem(fp.FAST, "dev", "cuda:0")
    monkeypatch.setitem(fp._RUN, "ex", object())
    for res, force, freed in ((1 << 30, False, 0), (total // 4, False, 1), (1 << 30, True, 1)):
        reserved[0], fake_cuda["empty"] = res, 0
        fp._GPU["held"] = True
        fp._gunlock(force=force)
        assert fake_cuda["empty"] == freed and not fp._GPU["held"]
    monkeypatch.delitem(fp._RUN, "ex")
    reserved[0], fake_cuda["empty"] = 1 << 30, 0
    fp._GPU["held"] = True
    fp._gunlock()
    assert fake_cuda["empty"] == 1 and not fp._GPU["held"]
    fake_cuda["empty"] = 0
    fp._gempty()
    assert fake_cuda["empty"] == 1


def test_sample_boundary_vectorised_is_geos():
    """The vectorised boundary sampler gives GEOS's line_interpolate_point bit for bit (holes, multipolygons, repeated
    vertices), and the GEOS call is used when the probe fails."""
    import shapely

    from squadds.ml.capacitance._core._tlsq import geometry as Gm

    rng = np.random.default_rng(3)
    t = np.sort(rng.random(300)) * 2 * np.pi
    ext = np.c_[(400 + 60 * rng.random(300)) * np.cos(t), (400 + 60 * rng.random(300)) * np.sin(t)] + 1234.5678
    ext = np.insert(ext, 10, ext[10], axis=0)
    g = shapely.make_valid(shapely.Polygon(ext)).buffer(0).difference(shapely.box(1200, 1200, 1300, 1260))
    g = shapely.union(g, shapely.Point(3000.1, 7.3).buffer(17.0, quad_segs=16))
    assert Gm._vec_ok()
    new = Gm.sample_boundary(g)
    for poly in getattr(g, "geoms", [g]):
        for r in (poly.exterior, *poly.interiors):
            s = np.linspace(0, r.length, max(int(np.ceil(r.length / 0.25)), 4), endpoint=False)
            assert np.array_equal(Gm._ring_samples_vec(r, s), Gm._ring_samples_geos(r, s))
    old = Gm._VEC_OK[0]
    try:
        Gm._VEC_OK[0] = False
        assert np.array_equal(Gm.sample_boundary(g), new)
    finally:
        Gm._VEC_OK[0] = old


def test_overlap_worker_gets_edge_table():
    """The embedding worker runs with the caller's edge storage (the array table), so its row packs as fast as the
    sequential one."""
    from squadds.ml.capacitance._core import overlap as OV
    from squadds.ml.capacitance._core._tlsq.uge import blocks as B

    st = OV._settings()
    assert st["EDGE_TABLE"] == B.EDGE_TABLE
    old = dict(B.EDGE_TABLE)
    try:
        OV._apply(2, {**st, "EDGE_TABLE": {"on": not old["on"]}})
        assert B.EDGE_TABLE["on"] is (not old["on"])
    finally:
        B.EDGE_TABLE.update(old)
