"""The fast physics-prior solver (0.5.4): same answers as the solver before it, and not slower (integration: needs QCap).

Parity: QCap is run on each layout with ``TLSQ_PRIOR_FAST=0`` (the solver before 0.5.4, CPU only) and with the fast solver, in
this process: no entry of 0.1 fF or more may move by more than 1e-6 relative on the CPU (the default) or 3e-6 relative on a
CUDA GPU (``TLSQ_PRIOR_GPU=1``, Linux; skipped without CUDA). The GPU tolerance is wider because its measured margin is thin:
9.95e-7 on the windowed prior and 2.67e-6 (9.8e-4 fF) on the global-solve comparison. The stored matrices
(``TLSQ_PRIOR_FAST=0``) were computed on the machine named in ``reference.json``; elsewhere the physics priors differ slightly
between platforms (5e-3, as in ``test_ml_capacitance_parity.py``). Layouts: the four examples, the 1-, 5- and 9-qubit
lattices and a 2 x 2 crop of the 100-qubit chip (k2).

Speed: on two layouts with a reliable gain (lat1q 1.30x on an M5 Pro, 1.24x on 2 EPYC CPUs; shielded concentric 1.16x),
the best of 6 predictions with the fast solver must not be slower than the best of 6 without it (blocks of 3 in the order
without, with, with, without). The bound is loose on purpose (shared runners); the measured ratio is printed."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "capml" / "fastprior"
REF = json.loads((DATA / "reference.json").read_text(encoding="utf-8"))
MATS = np.load(DATA / "reference.npz")
LAYOUTS = sorted(REF["layouts"])
TOL_CPU, TOL_GPU, TOL_OTHER_MACHINE = 1e-6, 3e-6, 5e-3
SPEED_LAYOUTS = ["lattice_1q", "shielded_concentric"]


def g1(A, B, floor=0.1) -> float:
    """max |B - A| / |A| over the entries |A| >= floor (fF)."""
    m = np.abs(A) >= floor
    return float((np.abs(B - A)[m] / np.abs(A[m])).max())


@pytest.fixture(scope="module")
def qcap(released_capml_model):
    from squadds.ml.capacitance import CapacitancePredictor

    return CapacitancePredictor(released_capml_model("QCap"), threads=REF["threads"])


def _run(p, name, monkeypatch, fast: str, gpu: str = "0", repeats: int = 1):
    """QCap on one layout under a solver setting: a fresh prior stack, no cached priors or embedding before each repeat.
    Returns (matrix, installed fast arm, seconds per repeat)."""
    from squadds.ml.capacitance import predictor as PR
    from squadds.ml.capacitance._core import api as A
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    path = str(DATA / REF["layouts"][name])
    with monkeypatch.context() as m:
        m.setenv("TLSQ_PRIOR_FAST", fast)
        m.setenv("TLSQ_PRIOR_GPU", gpu)
        if fast == "0":
            m.setattr(fp, "_gpu_available", lambda: False)  # the reference solver on the CPU
        A._teardown()
        times = []
        for _ in range(repeats):
            PR.clear_cache()
            t = time.perf_counter()
            C = np.asarray(p.predict(path, max_conductors=10**6).matrix_fF, float)
            times.append(time.perf_counter() - t)
        arm = fp.STATE["fast"]
        A._teardown()
    return C, arm, times


@pytest.mark.integration
@pytest.mark.parametrize("name", LAYOUTS)
def test_fast_prior_cpu(qcap, monkeypatch, name):
    from squadds.ml.capacitance._runtime import machine

    a, arm_a, _ = _run(qcap, name, monkeypatch, "0")
    i, arm_i, _ = _run(qcap, name, monkeypatch, "1")
    assert (arm_a, arm_i) == (None, "eB")
    rel = g1(a, i)
    print(f"fast prior parity {name}: N {len(a)}, max rel {rel:.2e}, max {np.abs(i - a).max():.2e} fF")
    assert rel <= TOL_CPU, name
    ref = MATS[name]
    tol = TOL_CPU if machine() == REF["machine"] else TOL_OTHER_MACHINE
    assert a.shape == ref.shape and g1(ref, a) <= tol and g1(ref, i) <= tol, name


@pytest.mark.integration
@pytest.mark.parametrize("name", SPEED_LAYOUTS)
def test_fast_prior_not_slower(qcap, monkeypatch, name):
    _run(qcap, name, monkeypatch, "1")  # compile / load the solver kernels once
    t, arms = {"0": [], "1": []}, {"0": set(), "1": set()}
    for fast in ("0", "1", "1", "0"):  # ABBA blocks of 3: a runner that drifts faster or slower favours neither solver
        _, arm, ts = _run(qcap, name, monkeypatch, fast, repeats=3)
        t[fast] += ts
        arms[fast].add(arm)
    old, new = t["0"], t["1"]
    assert arms == {"0": {None}, "1": {"eB"}}
    print(
        f"fast prior speed {name} ({sys.platform}, {REF['threads']} threads): best of 6 {min(old):.2f} s -> {min(new):.2f} s, "
        f"{min(old) / min(new):.2f}x"
    )
    assert min(new) <= 1.0 * min(old), (name, old, new)


def _cuda() -> bool:
    try:
        import torch

        return sys.platform.startswith("linux") and torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _cuda(), reason="the GPU solver needs CUDA on Linux")
@pytest.mark.parametrize("name", LAYOUTS)
def test_fast_prior_gpu(qcap, monkeypatch, name):
    a, _, _ = _run(qcap, name, monkeypatch, "0")
    ii, arm, _ = _run(qcap, name, monkeypatch, "1", gpu="1")
    assert arm == "g60LU"
    assert g1(a, ii) <= TOL_GPU, name


def test_fast_prior_switch(monkeypatch):
    """TLSQ_PRIOR_FAST=0 turns the fast solver off; TLSQ_PRIOR_GPU=1 picks the GPU solver only with CUDA on Linux."""
    from squadds.ml.capacitance._core import fastprior_pkg as fp

    monkeypatch.setenv("TLSQ_PRIOR_FAST", "0")
    assert fp.fast_arm() is None
    monkeypatch.setenv("TLSQ_PRIOR_FAST", "1")
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "0")
    assert fp.fast_arm() == "eB"
    monkeypatch.setenv("TLSQ_PRIOR_GPU", "1")
    monkeypatch.setattr(fp, "_gpu_available", lambda: False)
    assert fp.fast_arm() == "eB"
    monkeypatch.setattr(fp, "_gpu_available", lambda: True)
    assert fp.fast_arm() == ("g60LU" if sys.platform.startswith("linux") else "eB")
