"""fastprior_pkg: switchable speed components for the FROZEN physical prior of the P2d GNN (micro_mom_loc at ppg 1.5
and 3, alpha 0.49685219816506904), installed by monkeypatching the loaded frozen vendor modules (never edited).

    import fastprior_pkg as fp
    fp.install(mode="exact")            # fv + parallel + hmat_vec (+ gpu if CUDA) (+ mixed if gated)
    fp.install(mode="exact_compiled")   # exact + numba H-matrix operator (closer to the dense solve; VAL-tested, A5)
    fp.install(mode="certified")        # exact + compiled + Rayleigh-Ritz solves with an error estimate (fp.certificates())
    fp.install(components=["fv", "compiled"])   # explicit set
    fp.uninstall()

Components (protocol and gates: agents/fastprior_pkg/PROTOCOL.md; sources cited per section, code reused verbatim
where possible, only module bindings changed):
  fv        value-preserving rejection-tail fix of the windowed solve (rejtail; bit-identical)
  parallel  forked window workers (the vendor's micro_mom(workers=k)); threads per worker limited (bit-identical)
  hmat_vec  the frozen H-matrix PCG (> 12,000 panels) with a vectorised kernel, frozen tolerances (<= 1e-6)
  compiled  numba H-matrix operator for the H-matrix PCG path: closer to the exact dense solve than the frozen
            H-matrix, but up to 1.4e-5 from it (fails strict parity; opt-in, used by certified)
  gpu       dense assembly + Cholesky on CUDA (only when torch.cuda is available)
  mixed     float32 Cholesky + float64 iterative refinement (only if gated, see MIXED_GATED)
  ritz      Rayleigh-Ritz window / local solves (template start, tau 1e-3, dense <= 3,000 panels), certified
  fast      (on top of exact / exact_compiled, see "fast solver") the faster window solves: (i) on the CPU by default,
            (ii) on a CUDA GPU by default on Linux (TLSQ_PRIOR_GPU=0: the CPU); TLSQ_PRIOR_FAST=0 turns them off
Parallel windows fork (the vendor's pool); on macOS they are always off (Accelerate is not fork-safe) and the prior
runs serially. Environment: TLSQ_PRIOR_CPUS (CPUs; default cgroup / affinity aware), TLSQ_PRIOR_WORKERS (window workers; default =
CPUs), TLSQ_PRIOR_MODE (default mode of install() without arguments).
Value hook: install(..., value_patch=fn) with fn(F, P, FL) -> undo callable (e.g. a prior-v2 patch once it passes)."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import inspect
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

FROZEN_DENSE_MAX = 12000  # the frozen proxy.DENSE_MAX: decides which attempts the frozen code could not solve (fv)
RITZ_CAL = 1.825367354114339  # varritz S0 calibration of the block-Jacobi estimate (s0_choice.json)
MIXED_GATED = True  # PROTOCOL.md G3 passed on Discovery x86 (A5): prior <= 4.4e-10, final matrix <= 4.5e-7
COMPONENTS = ("fv", "parallel", "hmat_vec", "compiled", "gpu", "mixed", "ritz")
CFG = dict(device="cuda", gpu_min=2000, gpu_dense_max=60000, rows=4096, ritz_tau=1e-3, ritz_maxit=12, ritz_dense_n=3000,
           ritz_start="tmpl", refine_steps=6, refine_tol=1e-13)
STATE = dict(mode=None, components=(), cpus=1, workers=1, gpu=False, value_patch=None, target=None, parallel_off=None, fast=None, fast_note=None)
F = P = FL = None  # bound vendor modules: fastprior, proxy, fastprior_loc
_ORIG: dict = {}
_UNDO: list = []
_PARENT = [0]
_CHILD = [False]
_TP: list = []
GPU_POOL = 24  # meshing workers that feed the GPU solver (TLSQ_PRIOR_WORKERS overrides)
STATS = dict(compiled_calls=0)  # per-process counters
LOG: list = []  # Ritz / exact solve records of the running prior call (certified mode)
CERTS: list = []  # one certificate per micro_mom_loc call (certified mode)
_CERT_FILE = [None]


# ------------------------------------------------------------------------------------------------ binding / CPUs


def bind(target="auto"):
    """Bind the frozen vendor modules: 'stage' (tlsq.embed of the geomfast stage), 'geomgnn' (the GNN Space bundle,
    geomgnn._tlsq.embed), or a tuple (fastprior, proxy, fastprior_loc). 'auto': whichever is loaded, else stage."""
    global F, P, FL
    if isinstance(target, tuple):
        F, P, FL = target
        STATE["target"] = "modules"
        return F, P, FL
    if target == "auto":
        target = "geomgnn" if "squadds.ml.capacitance._core._tlsq.embed.fastprior" in sys.modules else "stage"
        if target == "stage" and "tlsq.embed.fastprior" not in sys.modules:
            try:
                import tlsq.embed.fastprior  # noqa: F401
            except ImportError:
                target = "geomgnn"
    if target == "geomgnn":
        from squadds.ml.capacitance._core._tlsq.embed import fastprior as F_, fastprior_loc as FL_, proxy as P_
    else:
        from tlsq.embed import fastprior as F_, fastprior_loc as FL_, proxy as P_
    F, P, FL = F_, P_, FL_
    STATE["target"] = target
    return F, P, FL


def _cgroup_cpus():
    """CPU quota of this process's cgroup (v2 cpu.max along the cgroup path, or v1 cfs quota / period); None if none."""
    best = None
    try:
        lines = open("/proc/self/cgroup").read().splitlines()
    except OSError:
        lines = []
    paths = []
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            rel = parts[2].strip("/")
            segs = rel.split("/") if rel else []
            for k in range(len(segs), -1, -1):
                paths.append(os.path.join("/sys/fs/cgroup", *segs[:k], "cpu.max"))
    paths.append("/sys/fs/cgroup/cpu.max")
    for p in paths:
        try:
            q, per = open(p).read().split()[:2]
        except (OSError, ValueError):
            continue
        if q != "max" and float(per) > 0:
            v = float(q) / float(per)
            best = v if best is None else min(best, v)
    for d in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
        try:
            q = int(open(f"{d}/cpu.cfs_quota_us").read())
            per = int(open(f"{d}/cpu.cfs_period_us").read())
        except (OSError, ValueError):
            continue
        if q > 0 and per > 0:
            best = q / per if best is None else min(best, q / per)
    return best


def detect_cpus() -> int:
    """CPUs this process may use: TLSQ_PRIOR_CPUS, else min(cgroup quota, affinity, os.cpu_count())."""
    env = os.environ.get("TLSQ_PRIOR_CPUS")
    if env:
        return max(1, int(env))
    cands = [os.cpu_count() or 1]
    q = _cgroup_cpus()
    if q:
        cands.append(max(1, int(q)))
    if hasattr(os, "sched_getaffinity"):
        cands.append(len(os.sched_getaffinity(0)))
    return max(1, min(cands))


def _set_threads(n: int) -> None:
    """Limit BLAS / OpenMP (threadpoolctl), numba and the vendor's thread pool to n threads in this process."""
    try:
        from threadpoolctl import threadpool_limits
        _TP[:] = [threadpool_limits(n)]
    except Exception:  # noqa: BLE001  (no threadpoolctl / Accelerate: env vars at process start decide)
        pass
    if P is not None:
        P.NUM_THREADS = n
    try:
        import numba
        numba.set_num_threads(max(1, min(n, numba.config.NUMBA_NUM_THREADS)))
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------------ fv
# deploy/geomgnn/src/geomgnn/rejtail_fv.py (= scripts/rejtail/rt.py policy fv), keep_last_solved=True (frozen stage),
# with the "doomed" test on the frozen DENSE_MAX (a GPU-raised DENSE_MAX must not change which attempts solve).


def _fv_solve(c, wh, o, metals, cols, eps_r):
    t = time.perf_counter()
    t_asm = 0.0
    if len(c) <= P.DENSE_MAX:
        A = P._assemble(c, wh, P.rect_self(wh[:, 0], wh[:, 1]), eps_r, P.rect_potential)
        t_asm = time.perf_counter() - t
        Bm = (o[:, None] == cols[None, :]).astype(float)
        Q = F._sym_solve(A, Bm)
    else:
        Q = P.mom_solve_fast(c, wh, o, len(metals), eps_r)[:, cols]
    return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1), t_asm


def fv_window_solve(metals, n_core, h, budget, eps_r, all_rhs, levels=()):
    if all_rhs:
        return _ORIG["window_solve"](metals, n_core, h, budget, eps_r, all_rhs, levels)
    cols = np.arange(1, 1 + n_core)
    t_mesh = t_asm = t_sol = 0.0
    hh, cap, refined, majority = h, budget, 0, False
    hist = []
    while True:
        t = time.perf_counter()
        if not refined:
            c, wh, o, hh, n_raw = F._lite_mesh(metals, hh, cap, n_core, levels)
        elif levels:
            c, wh, o, hh, n_raw = F._graded_mesh(metals, n_core, hh, levels, majority)
        else:
            c, wh, o, hh, n_raw = P.mesh_flagship(metals, hh, cap, majority=majority)
        t_mesh += time.perf_counter() - t
        if not np.all(np.bincount(o, minlength=len(metals)) > 0):
            hist.append(("doomed",) if len(c) > FROZEN_DENSE_MAX else ("mesh", c, wh, o))
            ok = False
        else:
            t = time.perf_counter()
            try:
                R, ta = _fv_solve(c, wh, o, metals, cols, eps_r)
                t_asm += ta
                hist.append(("R", R))
                ok = True
            except np.linalg.LinAlgError:
                hist.append(("err",))
                ok = False
            t_sol += time.perf_counter() - t
        if ok or majority:
            break
        if refined < F.LITE_REFINE:
            hh, cap, refined = hh / 2, np.inf, refined + 1
        else:
            majority = True
    if ok:
        R = hist[-1][1]
    else:
        R = None
        t = time.perf_counter()
        for e in reversed(hist):
            if e[0] == "R":
                R = e[1]
                break
            if e[0] == "mesh":
                try:
                    R = _fv_solve(e[1], e[2], e[3], metals, cols, eps_r)[0]
                    break
                except np.linalg.LinAlgError:
                    continue
        t_sol += time.perf_counter() - t
        assert R is not None, "no attempt solved (the frozen code raises here too)"
    return R, {"h_um": hh, "panels": len(c), "raw": n_raw, "refined": refined, "majority": majority, "mesh_s": t_mesh,
               "assemble_s": t_asm, "solve_s": t_sol}


# ------------------------------------------------------------------------------------------------ parallel windows
# The vendor's micro_mom(workers=k) (ProcessPoolExecutor, fork); windows inherit the layout through fastprior._LITE.


def _micro_mom(*args, **kw):
    ba = _ORIG["micro_mom_sig"].bind(*args, **kw)
    if sys.platform == "darwin":  # never fork on macOS, whatever the caller asked for
        ba.arguments["workers"] = 1
    if STATE["workers"] > 1 and ba.arguments.get("workers", 1) <= 1:
        ba.arguments["workers"] = STATE["workers"]
    _PARENT[0] = os.getpid()
    return _ORIG["micro_mom"](*ba.args, **ba.kwargs)


def _child_setup():
    """First window job in a forked worker: threads per worker = CPUs // workers; CUDA is never used after fork."""
    if _CHILD[0] or os.getpid() == _PARENT[0]:
        return
    _CHILD[0] = True
    nw = max(1, min(STATE["workers"], len(F._LITE.get("cores", [0]))))
    _set_threads(max(1, STATE["cpus"] // nw))
    if STATE["gpu"]:
        STATE["gpu"] = False
        P.DENSE_MAX = FROZEN_DENSE_MAX


def _lite_job(k):
    _child_setup()
    if _CHILD[0] and _CERT_FILE[0]:
        i0 = len(LOG)
        out = _ORIG["lite_job"](k)
        recs = LOG[i0:]
        for r in recs:
            r["window"] = int(k)
        with open(_CERT_FILE[0], "a") as f:
            f.write("".join(json.dumps(_jsonable(r)) + "\n" for r in recs))
        return out
    i0 = len(LOG)
    out = _ORIG["lite_job"](k)
    for r in LOG[i0:]:
        r["window"] = int(k)
    return out


def _jsonable(r):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, np.floating) else v)) for k, v in r.items()}


# ------------------------------------------------------------------------------------------------ compiled operator
# scripts/varritz/hmat.py and scripts/varritz/fastop.py (numba H-matrix of the far kernel, exact near field, FFT image
# term, block-Jacobi leaf factors on the frozen cluster tree); bodies verbatim, `P` bound late.

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")  # fork-safe; GNU OpenMP aborts in forked window workers
try:
    import numba as nb
    nb.config.THREADING_LAYER = os.environ["NUMBA_THREADING_LAYER"]
except ImportError:  # compiled / ritz unavailable without numba
    nb = None

if nb is not None:
    @nb.njit(fastmath=True, cache=True)
    def _krow(x, y, i, b0, b1, out):
        for j in range(b0, b1):
            dx, dy = x[i] - x[j], y[i] - y[j]
            r2 = dx * dx + dy * dy
            out[j - b0] = 1.0 / np.sqrt(r2) if r2 > 0 else 0.0

    @nb.njit(fastmath=True, cache=True)
    def _aca(x, y, a0, a1, b0, b1, eps, kmax, U, V):
        m, n = a1 - a0, b1 - b0
        used_r = np.zeros(m, np.bool_)
        used_c = np.zeros(n, np.bool_)
        r = np.empty(n)
        u = np.empty(m)
        norm2 = 0.0
        i = 0
        k = 0
        while k < min(m, n, kmax):
            _krow(x, y, a0 + i, b0, b1, r)
            for q in range(k):
                ui = U[i, q]
                for j in range(n):
                    r[j] -= ui * V[j, q]
            used_r[i] = True
            jbest, vbest = -1, 0.0
            for j in range(n):
                if not used_c[j] and abs(r[j]) > vbest:
                    vbest, jbest = abs(r[j]), j
            if jbest < 0 or vbest == 0.0:
                return k
            piv = r[jbest]
            for j in range(n):
                V[j, k] = r[j] / piv
            _krow(x, y, b0 + jbest, a0, a1, u)
            for q in range(k):
                vj = V[jbest, q]
                for ii in range(m):
                    u[ii] -= vj * U[ii, q]
            for ii in range(m):
                U[ii, k] = u[ii]
            used_c[jbest] = True
            nu, nv = 0.0, 0.0
            for ii in range(m):
                nu += u[ii] * u[ii]
            for j in range(n):
                nv += V[j, k] * V[j, k]
            cross = 0.0
            for q in range(k):
                su, sv = 0.0, 0.0
                for ii in range(m):
                    su += u[ii] * U[ii, q]
                for j in range(n):
                    sv += V[j, k] * V[j, q]
                cross += su * sv
            norm2 += nu * nv + 2.0 * cross
            k += 1
            if nu * nv <= eps * eps * norm2:
                return k
            ibest, ub = -1, 0.0
            for ii in range(m):
                if not used_r[ii] and abs(u[ii]) > ub:
                    ub, ibest = abs(u[ii]), ii
            if ibest < 0:
                return k
            i = ibest
        return -1 if k >= kmax and k < min(m, n) else k

    @nb.njit(parallel=True, cache=True)
    def _build(x, y, lows, eps, kmax, Ubuf, Vbuf, uoff, voff, ranks, dense, doff, ddata):
        nl = lows.shape[0]
        for b in nb.prange(nl):
            a0, a1, b0, b1 = lows[b, 0], lows[b, 1], lows[b, 2], lows[b, 3]
            m, n = a1 - a0, b1 - b0
            U = Ubuf[uoff[b]:uoff[b] + m * kmax].reshape(m, kmax)
            V = Vbuf[voff[b]:voff[b] + n * kmax].reshape(n, kmax)
            ranks[b] = _aca(x, y, a0, a1, b0, b1, eps, kmax, U, V)
        nd = dense.shape[0]
        for b in nb.prange(nd):
            a0, a1, b0, b1 = dense[b, 0], dense[b, 1], dense[b, 2], dense[b, 3]
            n = b1 - b0
            row = np.empty(n)
            for i in range(a0, a1):
                _krow(x, y, i, b0, b1, row)
                ddata[doff[b] + (i - a0) * n:doff[b] + (i - a0 + 1) * n] = row

    @nb.njit(parallel=True, cache=True)
    def _apply(X, lows, kmax, Ubuf, Vbuf, uoff, voff, ranks, dense, doff, ddata, nthr, Y):
        n, mc = X.shape
        buf = np.zeros((nthr, n, mc))
        nl = lows.shape[0]
        nd = dense.shape[0]
        tot = nl + nd
        for t in nb.prange(nthr):
            B = buf[t]
            for b in range(t, tot, nthr):
                if b < nl:
                    a0, a1, b0, b1 = lows[b, 0], lows[b, 1], lows[b, 2], lows[b, 3]
                    m, nn = a1 - a0, b1 - b0
                    k = ranks[b]
                    U = Ubuf[uoff[b]:uoff[b] + m * kmax].reshape(m, kmax)[:, :k]
                    V = Vbuf[voff[b]:voff[b] + nn * kmax].reshape(nn, kmax)[:, :k]
                    B[a0:a1] += U @ (V.T @ X[b0:b1])
                    B[b0:b1] += V @ (U.T @ X[a0:a1])
                else:
                    q = b - nl
                    a0, a1, b0, b1 = dense[q, 0], dense[q, 1], dense[q, 2], dense[q, 3]
                    D = ddata[doff[q]:doff[q] + (a1 - a0) * (b1 - b0)].reshape(a1 - a0, b1 - b0)
                    B[a0:a1] += D @ X[b0:b1]
                    if a0 != b0:
                        B[b0:b1] += D.T @ X[a0:a1]
        for i in nb.prange(n):
            for c in range(mc):
                s = 0.0
                for t in range(nthr):
                    s += buf[t, i, c]
                Y[i, c] = s

    @nb.njit(parallel=True, fastmath=True, cache=True)
    def _far(x, y, Xt, Y, T=64):
        m, n = Xt.shape
        nt = (n + T - 1) // T
        for it in nb.prange(nt):
            r = np.empty(n)
            for i in range(it * T, min(n, it * T + T)):
                xi, yi = x[i], y[i]
                for j in range(n):
                    dx, dy = xi - x[j], yi - y[j]
                    r[j] = dx * dx + dy * dy
                r[i] = 1.0
                for j in range(n):
                    r[j] = 1.0 / np.sqrt(r[j])
                r[i] = 0.0
                for k in range(m):
                    s = 0.0
                    for j in range(n):
                        s += r[j] * Xt[k, j]
                    Y[i, k] = s


def _numba():
    if nb is None:
        raise ImportError("numba is required for the compiled / ritz components")
    return dict(nb=nb, build=_build, apply=_apply, far=_far)


@functools.lru_cache(maxsize=1)
def _openblas_max_threads() -> int | None:
    """Smallest compiled thread limit (MAX_THREADS=) of the OpenBLAS libraries in this process, None without OpenBLAS."""
    try:
        from threadpoolctl import threadpool_info
        libs = [d["filepath"] for d in threadpool_info() if d.get("internal_api") == "openblas"]
    except Exception:  # noqa: BLE001
        return None
    caps = []
    for path in libs:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for name in ("openblas_get_config", "openblas_get_config64_", "scipy_openblas_get_config", "scipy_openblas_get_config64_"):
            f = getattr(lib, name, None)
            if f is not None:
                f.restype = ctypes.c_char_p
                m = re.search(rb"MAX_THREADS=(\d+)", f() or b"")
                if m:
                    caps.append(int(m.group(1)))
                break
    return min(caps) if caps else None


@contextlib.contextmanager
def _blas_safe_threads():
    """numba threads of a kernel that calls BLAS (scipy's OpenBLAS) at most OpenBLAS's compiled MAX_THREADS: more concurrent
    callers overflow its buffer table ("precompiled NUM_THREADS exceeded"), and that path segfaulted at 72 threads on the
    GH200 (MAX_THREADS=64). The block partition stays as built, so the result is unchanged."""
    n = nb.get_num_threads()
    cap = _openblas_max_threads()
    if cap is None or n <= cap:
        yield
        return
    nb.set_num_threads(cap)
    try:
        yield
    finally:
        nb.set_num_threads(n)


class HFar:
    """Far kernel sum_{j != i} x_j / d_ij as an H-matrix (frozen block plan: leaf 128, eta 2). (varritz/hmat.py)"""

    def __init__(self, c, leaf=128, eta=2.0, eps=1e-7, kmax=48, nthr=None):
        K = _numba()
        self.perm, nodes = P._cluster_tree(c, leaf)
        self.x, self.y = np.ascontiguousarray(c[self.perm, 0]), np.ascontiguousarray(c[self.perm, 1])
        plan_l, plan_d = [], []

        def leafq(k):
            return nodes[k][4] < 0

        def rec(s, t):
            a0, a1, lo_s, hi_s, sl, sr = nodes[s]
            b0, b1, lo_t, hi_t, tl, tr = nodes[t]
            if s == t:
                if leafq(s):
                    plan_d.append((a0, a1, a0, a1))
                else:
                    rec(sl, sl), rec(sr, sr), rec(sl, sr)
                return
            gap = np.maximum(0.0, np.maximum(lo_s - hi_t, lo_t - hi_s))
            diam = min(np.sqrt(((hi_s - lo_s) ** 2).sum()), np.sqrt(((hi_t - lo_t) ** 2).sum()))
            if diam <= eta * np.sqrt((gap**2).sum()):
                plan_l.append((a0, a1, b0, b1))
            elif leafq(s) and leafq(t):
                plan_d.append((a0, a1, b0, b1))
            elif leafq(s):
                rec(s, tl), rec(s, tr)
            elif leafq(t):
                rec(sl, t), rec(sr, t)
            else:
                for u in (sl, sr):
                    for v in (tl, tr):
                        rec(u, v)

        rec(0, 0)
        lows = np.array(plan_l, np.int64).reshape(-1, 4)
        dense = np.array(plan_d, np.int64).reshape(-1, 4)
        m = lows[:, 1] - lows[:, 0]
        nn = lows[:, 3] - lows[:, 2]
        uoff = np.r_[0, np.cumsum(m * kmax)][:-1]
        voff = np.r_[0, np.cumsum(nn * kmax)][:-1]
        Ubuf, Vbuf = np.zeros(int((m * kmax).sum())), np.zeros(int((nn * kmax).sum()))
        dsz = (dense[:, 1] - dense[:, 0]) * (dense[:, 3] - dense[:, 2])
        doff = np.r_[0, np.cumsum(dsz)][:-1]
        ddata = np.zeros(int(dsz.sum()))
        ranks = np.zeros(len(lows), np.int64)
        K["build"](self.x, self.y, lows, eps, kmax, Ubuf, Vbuf, uoff, voff, ranks, dense, doff, ddata)
        bad = ranks < 0
        if bad.any():  # rank above kmax: these blocks become dense
            extra = lows[bad]
            lows = lows[~bad]
            keep_u, keep_v = uoff[~bad], voff[~bad]
            ranks = ranks[~bad]
            uoff, voff = keep_u, keep_v
            esz = (extra[:, 1] - extra[:, 0]) * (extra[:, 3] - extra[:, 2])
            eoff = np.r_[0, np.cumsum(esz)][:-1]
            edata = np.zeros(int(esz.sum()))
            K["build"](self.x, self.y, np.zeros((0, 4), np.int64), eps, kmax, Ubuf, Vbuf, uoff[:0], voff[:0], ranks[:0], extra, eoff, edata)
            doff = np.r_[doff, eoff + len(ddata)]
            ddata = np.r_[ddata, edata]
            dense = np.r_[dense, extra]
        self.args = (lows, kmax, Ubuf, Vbuf, uoff, voff, ranks, dense, doff, ddata)
        self.nthr = nthr or K["nb"].get_num_threads()
        self.n_low, self.n_dense, self.mean_rank = len(lows), len(dense), float(ranks.mean()) if len(ranks) else 0.0
        self.n_converted = int(bad.sum())

    def __call__(self, X):
        Xp = np.ascontiguousarray(X[self.perm])
        Yp = np.empty_like(Xp)
        with _blas_safe_threads():
            _numba()["apply"](Xp, *self.args, self.nthr, Yp)
        Y = np.empty_like(Yp)
        Y[self.perm] = Yp
        return Y


def _lagrange(u, q):
    i0 = np.floor(u).astype(np.int64) - (q // 2 - 1)
    t = u - i0
    w = np.ones((len(u), q))
    for a in range(q):
        for b in range(q):
            if a != b:
                w[:, a] *= (t - b) / (a - b)
    return i0, w


class ImageConv:
    """Smooth finite-substrate image kernel (proxy._image_correction, exact series) by grid convolution. (fastop.py)"""

    def __init__(self, c, eps_r, spacing_frac=1 / 16, q=6):
        from scipy.sparse import csr_matrix
        P._image_correction(np.zeros(1), eps_r)
        key = (P.SUBSTRATE["model"], float(P.SUBSTRATE["t_um"]), float(eps_r))
        _, _, w, D = P._IMG_CACHE[key]
        self.w, self.D = w, D
        h = spacing_frac * D.min()
        lo = c.min(0) - (q // 2 + 1) * h
        u = (c - lo) / h
        ix0, wx = _lagrange(u[:, 0], q)
        iy0, wy = _lagrange(u[:, 1], q)
        nx, ny = int(ix0.max()) + q + 1, int(iy0.max()) + q + 1
        rows = np.repeat(np.arange(len(c)), q * q)
        gx = (ix0[:, None, None] + np.arange(q)[None, :, None]) * np.ones((1, 1, q), np.int64)
        gy = (iy0[:, None, None] + np.arange(q)[None, None, :]) * np.ones((1, q, 1), np.int64)
        vals = (wx[:, :, None] * wy[:, None, :]).ravel()
        self.W = csr_matrix((vals, (rows, (gx * ny + gy).ravel())), shape=(len(c), nx * ny))
        self.nx, self.ny = nx, ny
        Lx, Ly = 2 * nx, 2 * ny
        ax = np.minimum(np.arange(Lx), Lx - np.arange(Lx)) * h
        ay = np.minimum(np.arange(Ly), Ly - np.arange(Ly)) * h
        rho = np.sqrt(ax[:, None] ** 2 + ay[None, :] ** 2)
        Kk = sum(wn / np.sqrt(rho**2 + Dn * Dn) for wn, Dn in zip(w, D))
        self.Kf = np.fft.rfft2(Kk)
        self.L = (Lx, Ly)

    def __call__(self, X):
        G = (self.W.T @ X).reshape(self.nx, self.ny, -1)
        out = np.empty((self.nx * self.ny, X.shape[1]))
        for k in range(X.shape[1]):
            f = np.fft.irfft2(np.fft.rfft2(G[:, :, k], s=self.L) * self.Kf, s=self.L)[: self.nx, : self.ny]
            out[:, k] = f.ravel()
        return self.W @ out


class FastOp:
    """The frozen panel operator, matrix-free; bj(): block-Jacobi on the frozen cluster tree's leaves. (fastop.py)"""

    def __init__(self, c, wh, o, eps_r, M, leaf=128, h_min_n=4000, h_eps=1e-8):
        from scipy.sparse import csr_matrix
        t = time.perf_counter()
        self.H = None
        if len(c) >= h_min_n:
            self.H = HFar(c, eps=h_eps)
        self.t_hmat = time.perf_counter() - t
        t = time.perf_counter()
        self.c, self.wh, self.o, self.n, self.M = c, wh, o, len(c), M
        self.B = (o[:, None] == np.arange(M)[None]).astype(float)
        self.k = 4 * np.pi * P.EPS0_FF_PER_UM * (eps_r + 1) / 2
        self.x, self.y = np.ascontiguousarray(c[:, 0]), np.ascontiguousarray(c[:, 1])
        ii, jj = P._near_pairs(c, wh.max(1))
        d = np.sqrt(((c[ii] - c[jj]) ** 2).sum(1))
        near = 0.5 * (P.rect_potential(c[ii], c[jj], wh[jj]) + P.rect_potential(c[jj], c[ii], wh[ii])) - 1.0 / d
        dg = P.rect_self(wh[:, 0], wh[:, 1])
        n = self.n
        self.N = csr_matrix((np.r_[near, near, dg], (np.r_[ii, jj, np.arange(n)], np.r_[jj, ii, np.arange(n)])), shape=(n, n))
        self.t_near = time.perf_counter() - t
        t = time.perf_counter()
        self.img = ImageConv(c, eps_r) if P._image_correction(np.zeros(1), eps_r) is not None else None
        self.t_img = time.perf_counter() - t
        t = time.perf_counter()
        perm, nodes = P._cluster_tree(c, leaf)
        self.leaves = []
        img0 = P._image_correction
        for a0, a1, lo, hi, l, r in nodes:
            if l >= 0:
                continue
            ix = np.sort(perm[a0:a1])
            cc = c[ix]
            dd = np.sqrt(((cc[:, None] - cc[None]) ** 2).sum(-1))
            np.fill_diagonal(dd, 1.0)
            A = 1.0 / dd
            np.fill_diagonal(A, 0.0)
            A += self.N[ix][:, ix].toarray()
            if self.img is not None:
                np.fill_diagonal(dd, 0.0)
                A += img0(dd, eps_r, exact=True)
            self.leaves.append((ix, cho_factor(A / self.k, lower=True)))
        self.t_blocks = time.perf_counter() - t

    def matvec(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.H is not None:
            Y = self.H(X)
        else:
            Y = np.empty_like(X)
            _numba()["far"](self.x, self.y, np.ascontiguousarray(X.T), Y)
        Y += self.N @ X
        if self.img is not None:
            Y += self.img(X)
        return Y / self.k

    def bj(self, R):
        Z = np.zeros_like(R)
        for ix, cf in self.leaves:
            Z[ix] = cho_solve(cf, R[ix], check_finite=False)
        return Z


def compiled_pcg(c, wh, o, n_metals, eps_r):
    """Panel charges (n, n_metals) by the frozen block-Jacobi PCG (proxy._HMatrix.pcg: all columns, stop when every
    column's relative residual < HMAT tol, LinAlgError after maxit) on the compiled operator. A zero right-hand-side
    column (a metal without panels) gives residual 0/0 = NaN forever, so it raises at once instead of after maxit."""
    STATS["compiled_calls"] += 1
    B = (o[:, None] == np.arange(n_metals)[None, :]).astype(float)
    bn = np.sqrt((B * B).sum(0))
    if not np.all(bn > 0):
        raise np.linalg.LinAlgError("H-matrix PCG: a metal without panels (zero right-hand side; frozen: NaN residual)")
    op = FastOp(c, wh, o, eps_r, n_metals, h_eps=P.HMAT["eps"])
    tol, maxit = P.HMAT["tol"], P.HMAT["maxit"]
    X, R = np.zeros_like(B), B.copy()
    Z = op.bj(R)
    Pd, rz = Z.copy(), (R * Z).sum(0)
    res = np.inf
    for it in range(maxit):
        AP = op.matvec(Pd)
        al = rz / (Pd * AP).sum(0)
        X += al * Pd
        R -= al * AP
        res = (np.sqrt((R * R).sum(0)) / bn).max()
        if res < tol:
            return X
        if not np.isfinite(res):
            break
        Z = op.bj(R)
        rzn = (R * Z).sum(0)
        Pd = Z + (rzn / rz) * Pd
        rz = rzn
    raise np.linalg.LinAlgError(f"compiled H-matrix PCG did not converge (residual {res:.1e})")


def _mom_solve_fast(c, wh, o, n_metals, eps_r=11.45, dense_max=None):
    n = len(c)
    if n <= (P.DENSE_MAX if dense_max is None else dense_max) or "compiled" not in STATE["components"]:
        return _ORIG["mom_solve_fast"](c, wh, o, n_metals, eps_r, dense_max)
    return compiled_pcg(c, wh, o, n_metals, eps_r)


# ------------------------------------------------------------------------------------------------ hmat_vec (fastmom.py)
# scripts/geomfast/fastmom.py: the frozen H-matrix (same cluster tree, ACA, block-Jacobi PCG, FROZEN tolerances) with a
# vectorised kernel (no per-row scipy sparse slicing, no Python loop over image charges or ACA ranks). Only the H-matrix
# kernel is patched (proxy._image_correction and the dense path are untouched).


def _hv_images(eps_r):
    P._image_correction(np.zeros(1), eps_r)
    key = (P.SUBSTRATE["model"], float(P.SUBSTRATE["t_um"]), float(eps_r))
    w, D = P._IMG_CACHE[key][2:]
    return np.asarray(w, float), np.asarray(D, float) ** 2


def _hv_kernel_init(self, c, wh, eps_r, perm):
    _ORIG["Kernel.__init__"](self, c, wh, eps_r, perm)
    N = self.N.tocsr()
    N.sort_indices()
    self.indptr, self.indices, self.data = N.indptr, N.indices, N.data
    self.w, self.D2 = _hv_images(eps_r) if self.img else (None, None)


def _hv_corr(self, d):
    return np.sqrt((d * d)[..., None] + self.D2) ** -1 @ self.w


def _hv_row(self, i, b0, b1):
    d = np.sqrt((self.x[i] - self.x[b0:b1]) ** 2 + (self.y[i] - self.y[b0:b1]) ** 2)
    r = 1.0 / d
    if self.img:
        r += _hv_corr(self, d)
    s, e = self.indptr[i], self.indptr[i + 1]
    if e > s:
        ix = self.indices[s:e]
        lo, hi = np.searchsorted(ix, (b0, b1))
        if hi > lo:
            r[ix[lo:hi] - b0] += self.data[s + lo:s + hi]
    return r / self.k


def _hv_block(self, a0, a1, b0, b1):
    d = np.sqrt((self.x[a0:a1, None] - self.x[None, b0:b1]) ** 2 + (self.y[a0:a1, None] - self.y[None, b0:b1]) ** 2)
    corr = _hv_corr(self, d) if self.img else None
    if a0 == b0:
        d[np.arange(a1 - a0), np.arange(a1 - a0)] = 1.0
    A = 1.0 / d
    if corr is not None:
        A += corr
    s, e = self.indptr[a0], self.indptr[a1]
    if e > s:
        ix = self.indices[s:e]
        rr = np.repeat(np.arange(a1 - a0), np.diff(self.indptr[a0:a1 + 1]))
        m = (ix >= b0) & (ix < b1)
        np.add.at(A, (rr[m], ix[m] - b0), self.data[s:e][m])
    return A / self.k


def _hv_aca(K, a0, a1, b0, b1, eps, max_rank):
    m, n = a1 - a0, b1 - b0
    R = min(m, n, max_rank)
    U, V = np.empty((m, R)), np.empty((n, R))
    used_r, used_c = np.zeros(m, bool), np.zeros(n, bool)
    i, norm2, k = 0, 0.0, 0
    for _ in range(R):
        r = K.row(a0 + i, b0, b1)
        if k:
            r -= V[:, :k] @ U[i, :k]
        rm = np.where(used_c, 0.0, np.abs(r))
        j = int(np.argmax(rm))
        if rm[j] == 0.0:
            break
        v = r / r[j]
        u = K.row(b0 + j, a0, a1)
        if k:
            u -= U[:, :k] @ V[j, :k]
        used_r[i], used_c[j] = True, True
        nu, nv = float(u @ u), float(v @ v)
        norm2 += nu * nv + (2 * float((U[:, :k].T @ u) @ (V[:, :k].T @ v)) if k else 0.0)
        U[:, k], V[:, k] = u, v
        k += 1
        if nu * nv <= eps**2 * norm2:
            break
        um = np.where(used_r, 0.0, np.abs(u))
        i = int(np.argmax(um))
        if um[i] == 0.0:
            break
    else:
        return None
    return U[:, :k].copy(), V[:, :k].copy()


def _hv_mom_solve_fast(c, wh, o, n_metals, eps_r=11.45, dense_max=None):
    """The frozen mom_solve_fast (vectorised kernel); a zero right-hand-side column raises at once (frozen: after maxit)."""
    if len(c) > (P.DENSE_MAX if dense_max is None else dense_max) and not np.all(np.bincount(o, minlength=n_metals) > 0):
        raise np.linalg.LinAlgError("H-matrix PCG: a metal without panels (zero right-hand side; frozen: NaN residual)")
    return _ORIG["mom_solve_fast"](c, wh, o, n_metals, eps_r, dense_max)


# ------------------------------------------------------------------------------------------------ gpu (fastgpu.py)


class _Dev:
    def __init__(self, t):
        self.t = t


def _gpu_assemble(c, wh, diag, eps_r, near):
    n = len(c)
    if not STATE["gpu"] or n < CFG["gpu_min"]:
        return _ORIG["assemble"](c, wh, diag, eps_r, near)
    import torch
    dev = CFG["device"]
    k = 4 * np.pi * P.EPS0_FF_PER_UM * (eps_r + 1) / 2
    img = P._image_correction(np.zeros(1), eps_r) is not None
    if img:
        key = (P.SUBSTRATE["model"], float(P.SUBSTRATE["t_um"]), float(eps_r))
        du, T = P._IMG_CACHE[key][:2]
        T = torch.as_tensor(T, dtype=torch.float64, device=dev)
    x = torch.as_tensor(c[:, 0], dtype=torch.float64, device=dev)
    y = torch.as_tensor(c[:, 1], dtype=torch.float64, device=dev)
    A = torch.empty((n, n), dtype=torch.float64, device=dev)
    for r0 in range(0, n, CFG["rows"]):
        r1 = min(r0 + CFG["rows"], n)
        d = torch.sqrt((x[r0:r1, None] - x[None, :]) ** 2 + (y[r0:r1, None] - y[None, :]) ** 2)
        if img:
            u = d / du
            j = torch.clamp(u.floor().long(), 0, len(T) - 2)
            f = u - j
            corr = T[j] + f * (T[j + 1] - T[j])
        d[torch.arange(r1 - r0, device=dev), torch.arange(r0, r1, device=dev)] = 1.0
        blk = 1.0 / d
        if img:
            blk += corr
        A[r0:r1] = blk / k
    ii, jj = P._near_pairs(c, wh.max(1))
    if len(ii):
        v = 0.5 * (near(c[ii], c[jj], wh[jj]) + near(c[jj], c[ii], wh[ii])) / k
        if img:
            v = v + P._image_correction(np.sqrt(((c[ii] - c[jj]) ** 2).sum(1)), eps_r) / k
        vi = torch.as_tensor(v, dtype=torch.float64, device=dev)
        ti, tj = torch.as_tensor(ii, device=dev), torch.as_tensor(jj, device=dev)
        A[ti, tj] = vi
        A[tj, ti] = vi
    dg = diag / k if not img else (diag + P._image_correction(np.zeros(1), eps_r)[0]) / k
    A[torch.arange(n, device=dev), torch.arange(n, device=dev)] = torch.as_tensor(dg, dtype=torch.float64, device=dev)
    return _Dev(A)


def _gpu_chol(A, B):
    import torch
    L, info = torch.linalg.cholesky_ex(A.t)
    if int(info) > 0:
        raise np.linalg.LinAlgError("not positive definite (device Cholesky)")
    Bt = torch.as_tensor(np.ascontiguousarray(B), dtype=torch.float64, device=A.t.device)
    X = torch.cholesky_solve(Bt, L).cpu().numpy()
    A.t = None  # the matrix is not used after a successful solve: release it and the allocator cache (shared GPU)
    del L, Bt
    torch.cuda.empty_cache()
    return X


# ------------------------------------------------------------------------------------------------ mixed (fastmom.py)


def _mixed_chol(A, B):
    from scipy.linalg.blas import dsymm
    try:
        cf = cho_factor(A.astype(np.float32, order="F"), lower=True, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError:
        return _ORIG["chol_solve"](A.copy(order="F"), B)
    B = np.asfortranarray(B, dtype=float)
    X = cho_solve(cf, B.astype(np.float32), check_finite=False).astype(float)
    bn = np.linalg.norm(B, axis=0)
    for _ in range(CFG["refine_steps"]):
        R = B - dsymm(1.0, A, X, side=0, lower=1)
        if (np.linalg.norm(R, axis=0) <= CFG["refine_tol"] * bn).all():
            return X
        X += cho_solve(cf, R.astype(np.float32), check_finite=False)
    return _ORIG["chol_solve"](A.copy(order="F"), B)


def _chol_solve(A, B):
    if isinstance(A, _Dev):
        return _gpu_chol(A, B)
    if "mixed" in STATE["components"]:
        return _mixed_chol(A, B)
    return _ORIG["chol_solve"](A, B)


def _sym_solve(A, B):
    if not isinstance(A, _Dev):
        if "mixed" not in STATE["components"]:
            return _ORIG["sym_solve"](A, B)
        try:  # = _ORIG["sym_solve"] without its copy of A: _mixed_chol only reads A (its float64 fallbacks copy it)
            return _mixed_chol(A, B)
        except np.linalg.LinAlgError:
            from scipy.linalg import solve
            return solve(A, B, lower=True, assume_a="sym", overwrite_a=True, check_finite=False)
    if A.t.shape[0] > FROZEN_DENSE_MAX:
        return _gpu_chol(A, B)
    try:
        return _gpu_chol(A, B)
    except np.linalg.LinAlgError:
        from scipy.linalg import solve
        return solve(A.t.cpu().numpy(), B, lower=True, assume_a="sym", overwrite_a=True, check_finite=False)


# ------------------------------------------------------------------------------------------------ ritz (certified)
# scripts/varritz/vr.py (templates, Ritz) and scripts/varritz/ritzprior.py (window / local loops, A5 dense dispatch).


def edge_geometry(metals, c, wh, o):
    import shapely
    n, M = len(c), len(metals)
    d, a, g = np.zeros(n), np.zeros(n), np.zeros(n)
    D = np.zeros((n, M))
    pts = shapely.points(c)
    for k in range(M):
        ix = np.nonzero(o == k)[0]
        if not len(ix):
            continue
        bd = metals[k].boundary
        shapely.prepare(bd)
        ln = shapely.shortest_line(pts[ix], bd)
        xy = shapely.get_coordinates(ln).reshape(-1, 2, 2)
        v = xy[:, 0] - xy[:, 1]
        dk = np.sqrt((v**2).sum(1))
        nv = np.where(dk[:, None] > 0, v / np.maximum(dk, 1e-300)[:, None], 0.7071)
        d[ix], a[ix] = dk, np.abs(nv[:, 0]) * wh[ix, 0] + np.abs(nv[:, 1]) * wh[ix, 1]
        others = shapely.union_all([metals[j] for j in range(M) if j != k])
        shapely.prepare(others)
        g[ix] = shapely.distance(shapely.points(xy[:, 1]), others)
    for j in range(M):
        shapely.prepare(metals[j])
        D[:, j] = shapely.distance(pts, metals[j])
    return d, a, np.maximum(g, 1e-9), D


def templates(d, a, g):
    lo, hi = np.maximum(d - a / 2, 0.0), d + a / 2
    w = np.maximum(hi - lo, 1e-12)
    s = 2 * (np.sqrt(hi) - np.sqrt(lo)) / w
    gg = 2 * (np.arcsinh(np.sqrt(hi / g)) - np.arcsinh(np.sqrt(lo / g))) / w
    return {"u": np.ones_like(d), "s": s, "g": gg}


def _orth_blocks(V, o, M):
    out = []
    for k in range(M):
        ix = np.nonzero(o == k)[0]
        cols = np.nonzero(np.abs(V[ix]).sum(0) > 0)[0]
        if not len(cols):
            continue
        Vk = V[np.ix_(ix, cols)]
        Vk = Vk / np.maximum(np.linalg.norm(Vk, axis=0), 1e-300)
        U, s, _ = np.linalg.svd(Vk, full_matrices=False)
        keep = s > 1e-10 * s[0]
        W = np.zeros((len(o), int(keep.sum())))
        W[ix] = U[:, keep]
        out.append(W)
    return np.hstack(out)


def ritz(V, PV, B):
    G = V.T @ PV
    G = 0.5 * (G + G.T)
    Fm = V.T @ B
    try:
        Y = cho_solve(cho_factor(G, lower=True), Fm)
    except np.linalg.LinAlgError:
        lam, U = eigh(G)
        keep = lam > 1e-13 * lam.max()
        Y = U[:, keep] @ ((U[:, keep].T @ Fm) / lam[keep, None])
    CV = Fm.T @ Y
    return 0.5 * (CV + CV.T), Y, B - PV @ Y


def start_basis(metals, c, wh, o, kind, op, B):
    M = len(metals)
    if kind == "pcg":
        Z = op.bj(B)
        return Z / np.maximum(np.linalg.norm(Z, axis=0), 1e-300)
    area = wh[:, 0] * wh[:, 1]
    d, a, g, _ = edge_geometry(metals, c, wh, o)
    T = templates(d, a, g)
    return _orth_blocks(np.hstack([np.where((o == k)[:, None], (T[nm] * area)[:, None], 0.0)
                                   for k in range(M) for nm in "usg"]), o, M)


def criterion(CV, est, floor=0.1):
    e = np.sqrt(np.maximum(np.diag(est), 0.0))
    return float(np.max(np.outer(e, e) / np.maximum(np.abs(CV), floor)))


def ritz_solve(metals, c, wh, o, eps_r, cols):
    tau, start, maxit = CFG["ritz_tau"], CFG["ritz_start"], CFG["ritz_maxit"]
    t0 = time.perf_counter()
    op = FastOp(c, wh, o, eps_r, len(metals))
    B = op.B
    V = start_basis(metals, c, wh, o, start, op, B)
    PV = op.matvec(V)
    for m in range(maxit + 1):
        CV, Y, R = ritz(V, PV, B)
        est = R.T @ op.bj(R)
        rel = criterion(CV, est)
        if rel <= tau or m == maxit:
            break
        Z = op.bj(R)
        Z /= np.maximum(np.linalg.norm(Z, axis=0), 1e-300)
        V, PV = np.hstack([V, Z]), np.hstack([PV, op.matvec(Z)])
    info = dict(n=len(c), steps=m, converged=rel <= tau, est_rel=rel, est_diag=np.diag(est).tolist(), k=V.shape[1],
                t=time.perf_counter() - t0)
    return (V @ Y)[:, np.asarray(cols)], info


def _frozen_solve(c, wh, o, eps_r, cols, all_rhs, n_metals):
    if len(c) <= P.DENSE_MAX:
        A = P._assemble(c, wh, P.rect_self(wh[:, 0], wh[:, 1]), eps_r, P.rect_potential)
        Bm = (o[:, None] == cols[None, :]).astype(float)
        return P._chol_solve(A, Bm) if all_rhs else F._sym_solve(A, Bm)
    return P.mom_solve_fast(c, wh, o, n_metals, eps_r)[:, cols]


def _ritz_dense_n():
    return max(CFG["ritz_dense_n"], CFG["gpu_dense_max"] if STATE["gpu"] else 0)


def _solve_mesh(metals, c, wh, o, eps_r, cols, all_rhs, kind):
    if len(c) <= _ritz_dense_n():  # A5 (and the GPU): exact solve, estimate 0
        Q = _frozen_solve(c, wh, o, eps_r, cols, all_rhs, len(metals))
        LOG.append(dict(kind=kind, ritz=None, exact=True, steps=0, n=len(c), est_rel=0.0, est_diag=[0.0] * len(metals)))
        return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)
    try:
        Q, info = ritz_solve(metals, c, wh, o, eps_r, cols)
        rec = dict(kind=kind, ritz=bool(info["converged"]), exact=False, **info)
        if not info["converged"]:
            raise np.linalg.LinAlgError("ritz not converged")
    except np.linalg.LinAlgError:
        LOG.append(dict(kind=kind, ritz=False, exact=True, fallback=True, steps=0, n=len(c), est_rel=0.0, est_diag=[0.0] * len(metals)))
        Q = _frozen_solve(c, wh, o, eps_r, cols, all_rhs, len(metals))
        return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)
    LOG.append(rec)
    return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)


def _last_good(R, ok, skipped, metals, eps_r, cols, all_rhs):
    if R is not None and (ok or not np.isnan(R).any()):
        return R
    for c, wh, o in reversed(skipped):
        try:
            Q = _frozen_solve(c, wh, o, eps_r, cols, all_rhs, len(metals))
            LOG.append(dict(kind="last_good", ritz=None, exact=True, steps=0, n=len(c), est_rel=0.0, est_diag=[0.0] * len(metals)))
            return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("no successful solve in the refinement sequence")


def _final_unpanelled(metals, c, wh, o, eps_r, cols, all_rhs):
    """Final majority mesh still missing a metal: the frozen solve (doomed above the frozen DENSE_MAX: it raises)."""
    if len(c) > FROZEN_DENSE_MAX:
        raise np.linalg.LinAlgError("final mesh misses a metal above DENSE_MAX (frozen: NaN PCG)")
    Q = _frozen_solve(c, wh, o, eps_r, cols, all_rhs, len(metals))
    LOG.append(dict(kind="window", ritz=None, exact=True, steps=0, n=len(c), est_rel=0.0, est_diag=[0.0] * len(metals)))
    return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)


def ritz_window_solve(metals, n_core, h, budget, eps_r, all_rhs, levels=()):
    cols = np.arange(len(metals)) if all_rhs else np.arange(1, 1 + n_core)
    t_mesh = t_sol = 0.0
    hh, cap, refined, majority = h, budget, 0, False
    skipped, R = [], None
    while True:
        t = time.perf_counter()
        if not refined:
            c, wh, o, hh, n_raw = F._lite_mesh(metals, hh, cap, n_core, levels)
        elif levels:
            c, wh, o, hh, n_raw = F._graded_mesh(metals, n_core, hh, levels, majority)
        else:
            c, wh, o, hh, n_raw = P.mesh_flagship(metals, hh, cap, majority=majority)
        t_mesh += time.perf_counter() - t
        t = time.perf_counter()
        full = bool(np.all(np.bincount(o, minlength=len(metals)) > 0))
        if not full and not majority:
            skipped.append((c, wh, o))
            if refined < F.LITE_REFINE:
                hh, cap, refined = hh / 2, np.inf, refined + 1
            else:
                majority = True
            continue
        try:
            if not full:
                R = _final_unpanelled(metals, c, wh, o, eps_r, cols, all_rhs)
            else:
                R = _solve_mesh(metals, c, wh, o, eps_r, cols, all_rhs, "window")
            off = np.ones(R.shape, bool)
            off[np.arange(len(cols)), cols] = False
            ok = bool(np.all(np.bincount(o, minlength=len(metals)) > 0) and (not all_rhs or np.all(R[off] < 0)))
        except np.linalg.LinAlgError:
            ok = False
        t_sol += time.perf_counter() - t
        if LOG:
            LOG[-1].update(accepted=ok, refined=refined)
        if ok or majority:
            break
        if refined < F.LITE_REFINE:
            hh, cap, refined = hh / 2, np.inf, refined + 1
        else:
            majority = True
    R = _last_good(R, ok, skipped, metals, eps_r, cols, all_rhs)
    return R, {"h_um": hh, "panels": len(c), "raw": n_raw, "refined": refined, "majority": majority, "mesh_s": t_mesh,
               "assemble_s": 0.0, "solve_s": t_sol}


def ritz_loc_solve(metals, H, h_floor, ppg, eps_r):
    t_mesh = t_sol = 0.0
    cols = np.arange(len(metals))
    refined, majority = 0, False
    skipped, R = [], None
    while True:
        t = time.perf_counter()
        c, wh, o, n_raw = FL.mesh_local(metals, H, h_floor, ppg, majority)
        t_mesh += time.perf_counter() - t
        t = time.perf_counter()
        full = bool(np.all(np.bincount(o, minlength=len(metals)) > 0))
        if not full and not majority:
            skipped.append((c, wh, o))
            if refined < F.LITE_REFINE:
                H, h_floor, refined = H / 2, h_floor / 2, refined + 1
            else:
                majority = True
            continue
        try:
            if not full:
                R = _final_unpanelled(metals, c, wh, o, eps_r, cols, True)
            else:
                R = _solve_mesh(metals, c, wh, o, eps_r, cols, True, "local")
            off = ~np.eye(len(metals), dtype=bool)
            ok = bool(np.all(np.bincount(o, minlength=len(metals)) > 0) and np.all(R[off] < 0))
        except np.linalg.LinAlgError:
            ok = False
        t_sol += time.perf_counter() - t
        if LOG:
            LOG[-1].update(accepted=ok, refined=refined)
        if ok or majority:
            break
        if refined < F.LITE_REFINE:
            H, h_floor, refined = H / 2, h_floor / 2, refined + 1
        else:
            majority = True
    R = _last_good(R, ok, skipped, metals, eps_r, cols, True)
    return R, {"H_um": H, "h_floor_um": h_floor, "h_min_um": float(wh.min()), "panels": len(c), "raw": n_raw,
               "refined": refined, "majority": majority, "mesh_s": t_mesh, "solve_s": t_sol}


def _micro_mom_loc(G, conds, eps_r=11.45, ppg=3.0, *args, **kw):
    """micro_mom_loc + a certificate (certified mode). Window records of forked workers come back through a file."""
    LOG.clear()
    fd, path = tempfile.mkstemp(prefix="fp_cert_", suffix=".jsonl")
    os.close(fd)
    _CERT_FILE[0] = path
    try:
        out = _ORIG["micro_mom_loc"](G, conds, eps_r, ppg, *args, **kw)
        with open(path) as f:
            LOG.extend(json.loads(ln) for ln in f if ln.strip())
    finally:
        _CERT_FILE[0] = None
        os.unlink(path)
    CERTS.append(_certificate(G, conds, out[0], list(LOG), ppg))
    return out


def _certificate(G, conds, C, recs, ppg):
    """Calibrated estimate (c = RITZ_CAL) of the prior's solver error: max relative entry error (0.1 fF floor) over the
    accepted solves; per-entry fF estimates c sqrt(e_i e_j) for a single-window single-frame layout (input order).
    Self entries of Ritz solves are lower bounds of the exact ones."""
    acc = [r for r in recs if r.get("accepted", True) and "est_rel" in r]
    cert = dict(ppg=ppg, n_solves=len(recs), n_ritz=sum(bool(r.get("ritz")) for r in recs),
                n_exact=sum(bool(r.get("exact")) for r in recs), n_fallback=sum(bool(r.get("fallback")) for r in recs),
                max_rel_est=RITZ_CAL * max((r["est_rel"] for r in acc), default=0.0), calibration=RITZ_CAL,
                windows=[dict(window=r.get("window"), n=r["n"], ritz=bool(r.get("ritz")), max_rel_est=RITZ_CAL * r["est_rel"])
                         for r in acc], entry_est_fF=None)
    if len(acc) == 1 and len(conds) <= 8:
        frames = F.canonical_frames(G, conds)
        e = np.maximum(np.asarray(acc[0]["est_diag"], float), 0.0)
        if len(frames) == 1 and len(e) == len(conds) + 1:
            inv = np.r_[0, np.argsort(frames[0][2]) + 1]
            ei = e[inv]
            cert["entry_est_fF"] = (RITZ_CAL * np.sqrt(np.outer(ei, ei))).tolist()
    return cert


def certificates(clear=True) -> list:
    out = list(CERTS)
    if clear:
        CERTS.clear()
    return out


# ------------------------------------------------------------------------------------------------ fast solver
# agents/gpu_prior (code_e: scripts/gpu_prior/gpu_prior.py 92aec3399445), installed on top of the stack (after the value patch).
# (i)  "eB", CPU (macOS, Windows, Linux without CUDA, or TLSQ_PRIOR_GPU=0): dense windows of >= 2,000 panels checked for
#      indefiniteness from the overlap block, an indefinite one solved by a float32 Cholesky + float64 Schur block +
#      refinement; block PCG for the H-matrix windows (the 0.5.3 PCG when it fails); memoised level-independent work,
#      ref_gap by an STRtree; on Linux one fork pool over the levels a request solves (TLSQ_PRIOR_WORKERS workers, default
#      all CPUs, either way fewer if the free memory does not hold one 12,000-panel window per worker; 1 = no pool; layouts
#      under 12 conductors never fork; a pool that cannot start or breaks: the windows in this process). Final matrix within
#      1e-6 relative of 0.5.3 (entries of 0.1 fF or more).
# (ii) "g60LU", Linux with a CUDA GPU (TLSQ_PRIOR_GPU=0 turns it off): windows meshed on forked CPU workers, dense fill and
#      Cholesky (LU when indefinite, up to 12,000 panels; above, refined as 0.5.3) on the GPU up to 60,000 panels or what the
#      device memory holds, one window on the device at a time per GPU (all of a user's processes; at most lock_wait s of
#      waiting); a window that runs out of device memory, or hits a CUDA error, is solved again by the CPU path (any CUDA
#      error but out-of-memory: the CPU path for the rest of the process). Within 3e-6 relative.
# TLSQ_PRIOR_FAST=0 turns both off (the 0.5.3 solver).
FAST = dict(cpu_indef=None, bpcg=False, refgap=False, memo=False, pool2=False, gpu=False, indef_min_n=2000, border_max=4000,
            indef_tol=1e-6, border_steps=10, refine_tol=1e-13, bpcg_tol=None, bpcg_rank=1e-10, pool_levels=(1.5, 3.0),
            pool_workers=None, pool_min_n=12, x_max=60000, gpu_min=2000, workers=None, rows=4096, dev="cuda",
            lock_wait=300.0)
FAST_ARMS = {"eB": dict(cpu_indef="border", bpcg=True, refgap=True, memo=True, pool2=True),
             "g60LU": dict(gpu=True, x_max=60000, refgap=True, memo=True)}
_FAST_MAIN = [0]
_FPREV: dict = {}
FAST_STATS = dict(detect=0, indef=0, border=0, border_ldl=0, bpcg=0, bpcg_fallback=0, p2_runs=0, p2_prefetched=0, p2_failed=0, p2_dropped=0,
                  pool_fallback=0, gpu_windows=0, gpu_fallback=0, gpu_off=0, gpu_nolock=0)


def _count(k, n=1):
    FAST_STATS[k] += n


def _env_off(name) -> bool:
    return os.environ.get(name, "1").strip().lower() in ("0", "false", "no", "off")


def fast_arm():
    """The fast solver this process installs: None (TLSQ_PRIOR_FAST=0: 0.5.3), 'g60LU' (Linux with CUDA, unless
    TLSQ_PRIOR_GPU=0 or a CUDA error turned the device off in this process), else 'eB'. 0, false, no and off (any case) all
    turn a switch off."""
    if _env_off("TLSQ_PRIOR_FAST"):
        return None
    if not _env_off("TLSQ_PRIOR_GPU") and sys.platform.startswith("linux") and not _GPU["dead"] and _gpu_available():
        return "g60LU"
    return "eB"


def _fmain() -> bool:
    return os.getpid() == _FAST_MAIN[0]


def pool_worker() -> None:
    """A spawned window worker (winpool): window jobs run in this process, never a pool of its own."""
    _FAST_MAIN[0] = -1
    _CHILD[0] = True


def _overlap_set(c, wh, o):
    import shapely
    boxes = shapely.box(c[:, 0] - wh[:, 0] / 2, c[:, 1] - wh[:, 1] / 2, c[:, 0] + wh[:, 0] / 2, c[:, 1] + wh[:, 1] / 2)
    a, b = shapely.STRtree(boxes).query(boxes, predicate="intersects")
    m = (a < b) & (o[a] != o[b])
    a, b = a[m], b[m]
    ov = shapely.area(shapely.intersection(boxes[a], boxes[b])) > 1e-9
    return np.unique(np.r_[a[ov], b[ov]])


def _sym_block(A, S):
    As = A[np.ix_(S, S)]
    return np.tril(As) + np.tril(As, -1).T


def detect_indef(A, c, wh, o):
    """(indefinite?, overlap panel set): min eigenvalue of the overlap block < -indef_tol x its max eigenvalue."""
    _count("detect")
    S = _overlap_set(c, wh, o)
    ind = False
    if 0 < len(S) <= FAST["border_max"]:
        ev = np.linalg.eigvalsh(_sym_block(A, S))
        ind = bool(ev[0] < -FAST["indef_tol"] * ev[-1])
    _count("indef", ind)
    return ind, S


def _ldl(A, B):
    from scipy.linalg import solve
    return solve(A, B, lower=True, assume_a="sym", overwrite_a=True, check_finite=False)


def border_solve(A, B, S):
    """A (lower triangle, Fortran) X = B by float32 Cholesky of the panels outside S, the float64 Schur complement on S and
    float64 refinement on the full system; LinAlgError when the clean block is not PD or refinement stalls."""
    from scipy.linalg import lu_factor, lu_solve
    from scipy.linalg.blas import dsymm
    _count("border")
    n = A.shape[0]
    cl = np.setdiff1d(np.arange(n), S)
    cf = cho_factor(A[np.ix_(cl, cl)].astype(np.float32, order="F"), lower=True, overwrite_a=True, check_finite=False)
    A12 = A[np.maximum(cl[:, None], S[None, :]), np.minimum(cl[:, None], S[None, :])]
    Y = cho_solve(cf, A12.astype(np.float32), check_finite=False).astype(float)
    lu = lu_factor(_sym_block(A, S) - A12.T @ Y, check_finite=False)

    def bs(R):
        y = cho_solve(cf, R[cl].astype(np.float32), check_finite=False).astype(float)
        x2 = lu_solve(lu, R[S] - A12.T @ y, check_finite=False)
        X = np.empty_like(R)
        X[cl] = y - Y @ x2
        X[S] = x2
        return X
    B = np.asfortranarray(B, dtype=float)
    X = bs(B)
    bn = np.linalg.norm(B, axis=0)
    for _ in range(FAST["border_steps"]):
        R = B - dsymm(1.0, A, X, side=0, lower=1)
        if (np.linalg.norm(R, axis=0) <= FAST["refine_tol"] * bn).all():
            return X
        X += bs(R)
    raise np.linalg.LinAlgError("bordered solve: refinement did not converge")


def block_pcg(c, wh, o, n_metals, eps_r, cols):
    """Panel charges for the metals `cols` by block PCG on the compiled operator and block-Jacobi preconditioner (FastOp); a
    metal without panels raises at once (as compiled_pcg)."""
    from scipy.linalg import qr
    _count("bpcg")
    tol = FAST["bpcg_tol"] or P.HMAT["tol"]
    Ball = (o[:, None] == np.arange(n_metals)[None, :]).astype(float)
    if not np.all(Ball.sum(0) > 0):
        raise np.linalg.LinAlgError("H-matrix PCG: a metal without panels (zero right-hand side; frozen: NaN residual)")
    B = np.ascontiguousarray(Ball[:, cols])
    bn = np.sqrt((B * B).sum(0))
    op = FastOp(c, wh, o, eps_r, n_metals, h_eps=P.HMAT["eps"])
    X, R = np.zeros_like(B), B.copy()

    def orth(Z):
        Qz, Rz, _ = qr(Z, mode="economic", pivoting=True, check_finite=False)
        d = np.abs(np.diag(Rz))
        k = int((d > FAST["bpcg_rank"] * d[0]).sum()) if len(d) and d[0] > 0 else 0
        return np.ascontiguousarray(Qz[:, :k])
    Pd = orth(op.bj(R))
    res = np.inf
    for _ in range(P.HMAT["maxit"]):
        if Pd.shape[1] == 0:
            break
        Q = op.matvec(Pd)
        G = Pd.T @ Q
        G = 0.5 * (G + G.T)
        al = np.linalg.solve(G, Pd.T @ R)
        X += Pd @ al
        R -= Q @ al
        res = (np.sqrt((R * R).sum(0)) / bn).max()
        if res < tol:
            return X
        if not np.isfinite(res):
            break
        Z = op.bj(R)
        Pd = orth(Z - Pd @ np.linalg.solve(G, Q.T @ Z))
    raise np.linalg.LinAlgError(f"block PCG did not converge (residual {res:.1e})")


def _dense_cpu(c, wh, o, metals, cols, eps_r, all_rhs):
    """priorv2._solve's dense branch with the indefinite-window detection (Q None: the solve as before)."""
    A = P._assemble(c, wh, P.rect_self(wh[:, 0], wh[:, 1]), eps_r, P.rect_potential)
    Bm = (o[:, None] == cols[None, :]).astype(float)
    if not isinstance(A, np.ndarray) or len(c) < FAST["indef_min_n"]:
        return A, Bm, None
    ind, S = detect_indef(A, c, wh, o)
    if not ind:
        return A, Bm, None
    if all_rhs:
        raise np.linalg.LinAlgError("not positive definite (detected: negative eigenvalue of the overlap block)")
    try:
        return A, Bm, border_solve(A, Bm, S)
    except np.linalg.LinAlgError:
        _count("border_ldl")
        return A, Bm, _ldl(A, Bm)


def _pv2_solve(c, wh, o, metals, cols, eps_r, all_rhs):
    """priorv2._solve with the indefinite-window solve and the block PCG."""
    if len(c) <= P.DENSE_MAX:
        A, Bm, Q = _dense_cpu(c, wh, o, metals, cols, eps_r, all_rhs)
        if Q is None:
            Q = P._chol_solve(A, Bm) if all_rhs else F._sym_solve(A, Bm)
        return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)
    if "compiled" in STATE["components"] and FAST["bpcg"]:
        try:
            Q = block_pcg(c, wh, o, len(metals), eps_r, cols)
        except np.linalg.LinAlgError:  # the 0.5.3 solve of this window (its compiled PCG, same outcome as 0.5.3)
            _count("bpcg_fallback")
            Q = _FPREV["mom_fast"](c, wh, o, len(metals), eps_r)[:, cols]
        return np.stack([Q[o == a].sum(0) for a in range(len(metals))], 1)
    return _FPREV["pv2_solve"](c, wh, o, metals, cols, eps_r, all_rhs)


def _mom_fast_bpcg(c, wh, o, n_metals, eps_r=11.45, dense_max=None):
    n = len(c)
    if n <= (P.DENSE_MAX if dense_max is None else dense_max) or "compiled" not in STATE["components"]:
        return _FPREV["mom_fast"](c, wh, o, n_metals, eps_r, dense_max)
    try:
        return block_pcg(c, wh, o, n_metals, eps_r, np.arange(n_metals))
    except np.linalg.LinAlgError:
        _count("bpcg_fallback")
        return _FPREV["mom_fast"](c, wh, o, n_metals, eps_r, dense_max)


def ref_gap_tree(metals, sliver=None):
    """fastprior_loc.ref_gap with the pair distances from an STRtree (same shapely.distance values, same order of
    arguments): sliver pairs within `sliver`, the smallest non-sliver gap within a growing radius."""
    import shapely
    sliver = FL.SLIVER_UM if sliver is None else sliver
    n = len(metals)
    if n < 12:
        return _FPREV["ref_gap"](metals, sliver)
    gmin, size = F._gap_size(metals)
    arr = np.empty(n, dtype=object)
    arr[:] = metals
    tree = shapely.STRtree(arr)
    seen: dict = {}

    def pairs(r):  # distances of every pair within r (each pair computed once over the growing radius)
        a, b = tree.query(arr, predicate="dwithin", distance=r)
        m = a < b
        a, b = a[m], b[m]
        new = [(i, j) for i, j in zip(a.tolist(), b.tolist()) if (i, j) not in seen]
        if new:
            ia, ib = np.array(new).T
            for (i, j), v in zip(new, shapely.distance(arr[ia], arr[ib]).tolist()):
                seen[(i, j)] = v
        return np.array([seen[(i, j)] for i, j in zip(a.tolist(), b.tolist())])
    r = max(4 * sliver, 2 * gmin)
    n_sl = None
    while r < 4 * size:
        d = pairs(r)
        if n_sl is None:
            n_sl = int((d < sliver).sum())  # every sliver pair is within r (r >= sliver)
        ok = d >= sliver
        if ok.any():
            return float(d[ok].min()), float(gmin), float(size), n_sl
        r *= 4
    return _FPREV["ref_gap"](metals, sliver)


_MEMO: dict = {}


def _memo(name, fn, key):
    """Memoise fn on key(*args): the id of every geometry object (each kept alive in the cache, so no id is reused while its
    entry lives), the value arguments and the substrate."""
    def g(*a, **kw):
        k, alive = key(*a, **kw)
        k = (name, P.SUBSTRATE.get("model"), P.SUBSTRATE.get("t_um"), F.ALPHA_GAP_SHARE) + k
        hit = _MEMO.get(k)
        if hit is not None:
            return hit[1]
        out = fn(*a, **kw)
        if len(_MEMO) > 64:
            _MEMO.clear()
        _MEMO[k] = ((alive, a, kw), out)
        return out
    g.__wrapped__ = fn
    return g


def _ids(objs):
    objs = tuple(objs)
    return tuple(map(id, objs)), objs


def _enc(v):
    return (v.dtype.str, v.shape, v.tobytes()) if isinstance(v, np.ndarray) else repr(v)


def _key_args(a, kw):
    return tuple(_enc(v) for v in a) + tuple((k, _enc(v)) for k, v in sorted(kw.items()))


def _key_gen(G, conds, *a, **kw):
    ids, alive = _ids([G, *conds])
    return ids + ("|",) + _key_args(a, kw), alive


def _key_metals(metals, *a, **kw):
    ids, alive = _ids(metals)
    return ids + ("|",) + _key_args(a, kw), alive


class _SerialEx:
    """Stand-in for the fork pool where there is none (Windows) or it is not safe (macOS: Accelerate): every window is
    prepared in the main process."""
    def submit(self, fn, *a):
        from concurrent.futures import Future
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:  # noqa: BLE001  (raised by .result(), as a pool would)
            f.set_exception(e)
        return f

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def _fast_child_init():
    _FAST_MAIN[0] = -1
    _CHILD[0] = True
    STATE["gpu"] = False
    _set_threads(1)
    P.DENSE_MAX = _cpu_dense_max()


def _cpu_dense_max() -> int:
    """proxy.DENSE_MAX of the CPU path (TLSQ_MOM_DENSE_MAX, else the frozen 12,000), as 0.5.3 has it."""
    return int(_ORIG.get("dense_max", FROZEN_DENSE_MAX))


_P2: dict = {}


def _p2_init():
    _fast_child_init()
    _set_threads(_P2["threads"])


def _p2_job(lv, k):
    """Worker: window k of level lv by the installed window job."""
    old = F._LITE
    F._LITE = _P2["L"][lv]
    try:
        return _P2["job"](k)
    finally:
        F._LITE = old


_WANT = [()]


@contextlib.contextmanager
def levels(lv):
    """One request that solves these prior levels in turn: the window pool prefetches only those (none outside this block),
    and every window run of the request is shut down when it ends."""
    _p2_drop()
    _WANT[0] = tuple(float(p) for p in lv)
    try:
        yield
    finally:
        _WANT[0] = ()
        _p2_drop()


def _level_of(L):
    """The level (cells per gap) of a window plan: a pool level when L['h'] is exactly gap / level, else gap / h."""
    for p in FAST["pool_levels"]:
        if L["h"] == L["gap"] / p:
            return p
    return L["gap"] / L["h"]


def _plan_key(L):
    """Everything a window job reads besides h: the geometry (ids; the run keeps them alive), the plan, the substrate and
    the installed window solver."""
    return (id(L["G"]), tuple(map(id, L["conds"])), float(L["gap"]), float(L["R_g"]), float(L["margin"]), float(L["budget"]),
            float(L["eps_r"]), float(L["fill_um"]), tuple(L["levels"]), tuple(tuple(int(i) for i in c) for c in L["cores"]),
            F.LITE_WINDOW_PPG[0], P.SUBSTRATE.get("model"), P.SUBSTRATE.get("t_um"), F.ALPHA_GAP_SHARE, id(F._window_solve),
            id(F._lite_window), STATE["value_patch"])


def _p2_drop(run=None):
    """Shut down and forget one window run (or all of them, GPU runs included)."""
    for r in list(_P2.get("runs", [])):
        if run is None or r is run:
            r["ex"].shutdown(wait=False, cancel_futures=True)
            _P2["runs"].remove(r)
            _count("p2_dropped", len(r["fut"]))  # windows solved or queued but never used
    if run is None:
        _g_drop()


def _avail_bytes():
    """Memory this process can still take: MemAvailable, or less under a cgroup limit (limit - usage of the process's
    cgroup and of every ancestor up to the root: a Slurm job's limit sits above the task's own cgroup); None if unknown."""
    def read(p):
        with open(p) as f:
            return f.read()

    out = []
    try:
        out += [int(ln.split()[1]) * 1024 for ln in read("/proc/meminfo").splitlines() if ln.startswith("MemAvailable:")]
        for ln in read("/proc/self/cgroup").splitlines():
            _, ctl, path = ln.split(":", 2)
            if ctl == "":
                root, files = "/sys/fs/cgroup", ("memory.max", "memory.current")
            elif "memory" in ctl.split(","):
                root, files = "/sys/fs/cgroup/memory", ("memory.limit_in_bytes", "memory.usage_in_bytes")
            else:
                continue
            segs = [x for x in path.split("/") if x]
            for k in range(len(segs), -1, -1):  # the cgroup, its ancestors and the root (a container's own cgroup)
                try:
                    lim, use = (read(os.path.join(root, *segs[:k], x)).strip() for x in files)
                except OSError:
                    continue
                if lim.isdigit() and int(lim) < 1 << 60:
                    out.append(int(lim) - int(use))
    except (OSError, ValueError):
        pass
    return min(out) if out else None


def _pool_size(n_jobs, default=None):
    """Window workers: TLSQ_PRIOR_WORKERS (else default, else the CPUs), no more than the jobs, and no more than the free
    memory holds at one largest dense window (20 n^2 bytes, n = the CPU path's dense limit) per worker."""
    w = FAST["pool_workers"] or default or STATE["cpus"]
    avail = _avail_bytes()
    if avail is not None:
        w = min(int(w), avail // (20 * _cpu_dense_max() ** 2))
    return max(1, min(int(w), n_jobs))


def _fork_threads(t) -> int:
    """BLAS threads of a forked worker: t if every BLAS this process loaded is fork-safe (OpenBLAS on pthreads or
    single-threaded, MKL sequential or on Intel OpenMP), else 1 (a GNU OpenMP BLAS can hang in a forked child)."""
    if t <= 1:
        return 1
    try:
        from threadpoolctl import threadpool_info
        blas = [d for d in threadpool_info() if d.get("user_api") == "blas"]
    except Exception:  # noqa: BLE001
        return 1
    safe = ("pthreads", "disabled", "sequential", "intel")
    return t if blas and all(d.get("threading_layer") in safe for d in blas) else 1


def _can_fork(nw, n_conds) -> bool:
    """A window pool: Linux, more than one worker, enough conductors, and not in a daemonic process (no children there)."""
    from multiprocessing import current_process
    return sys.platform.startswith("linux") and nw > 1 and n_conds >= FAST["pool_min_n"] and not current_process().daemon


def _p2_start():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    L = dict(F._LITE)
    lv = _level_of(L)
    Ls = {lv: L}
    W = _WANT[0]
    if lv in FAST["pool_levels"] and lv in W:  # prefetch the pool levels this request solves after this one, in its order
        i = W.index(lv)
        for p in W[i + 1:]:
            if p in FAST["pool_levels"] and p not in W[:i + 1]:
                Ls[p] = dict(L, h=L["gap"] / p)
    _P2.update(L=Ls)
    K = len(L["cores"])
    nw = _pool_size(K * len(Ls))
    order = [(p, k) for p in sorted(Ls, reverse=True) for k in range(K)]  # the finer (longer) level first
    ex = None
    # small layouts stay in this process: forking costs more than their windows (Space, 2 CPUs: the 9-pad symmetric layout
    # 0.21 -> 0.48 s with a pool, the 14-conductor lattice 5.50 -> 4.62 s)
    if _can_fork(nw, len(L["conds"])):
        _P2["threads"] = _fork_threads(max(1, STATE["cpus"] // nw))  # CPUs // workers threads per worker (fork-safe BLAS)
        try:
            ex = ProcessPoolExecutor(nw, mp_context=get_context("fork"), initializer=_p2_init)
            fut = {pk: ex.submit(_p2_job, *pk) for pk in order}
        except Exception:  # noqa: BLE001  (no pool: a fork refused for memory or processes) the windows in this process
            _count("pool_fallback")
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
            ex = None
    pool = ex is not None
    if not pool:
        ex = _SerialEx()
        fut = {pk: ex.submit(_p2_job, *pk) for pk in order}
    _count("p2_runs")
    _count("p2_prefetched", len(Ls) - 1)
    run = dict(ex=ex, fut=fut, key=_plan_key(L), L=Ls, left=K * len(Ls), pool=pool)
    _P2.setdefault("runs", []).append(run)
    return lv, run


def _p2_lite_job(k):
    if not _fmain():
        return _P2["job"](k)
    L = F._LITE
    lv = _level_of(L)
    run = None
    key = _plan_key(L)
    for r in _P2.get("runs", []):
        if (lv, k) in r["fut"] and r["key"] == key and L["h"] == r["L"][lv]["h"]:
            run = r
            break
    if run is None:
        if k != 0:
            return _P2["job"](k)
        lv, run = _p2_start()
    try:
        out = run["fut"].pop((lv, k)).result()
    except Exception:  # noqa: BLE001  (a failed window ends its run: nothing of it is matched again)
        _count("p2_failed")
        _p2_drop(run)
        if not run["pool"]:
            raise
        _count("pool_fallback")
        return _P2["job"](k)  # the pool broke (a worker killed, out of memory): this window and the run's others here
    except BaseException:
        _p2_drop(run)
        raise
    run["left"] -= 1
    if run["left"] == 0:
        run["ex"].shutdown(wait=True)
        _P2["runs"].remove(run)
    return out


# (ii) on the GPU


class _GDev:
    def __init__(self, t, n):
        self.t, self.n = t, n


_TT: dict = {}  # device image tables per substrate / eps_r
_RUN: dict = {}
_MEMO_WIN: dict = {}
_MEMO_MESH: dict = {}
_NEAR: dict = {}  # window k -> (c, wh, ii, jj): near-pair candidates of the first mesh, computed by the worker
_CUR = [None]


def _tables(eps_r, dev):
    """Image-term table on the device (cached per substrate / eps_r); None for the half-space kernel."""
    import torch
    if P._image_correction(np.zeros(1), eps_r) is None:
        return None
    key = (P.SUBSTRATE["model"], float(P.SUBSTRATE["t_um"]), float(eps_r), str(dev))
    if key not in _TT:
        if len(_TT) >= 8:
            _TT.clear()
        du, T = P._IMG_CACHE[key[:3]][:2]
        _TT[key] = (float(du), torch.as_tensor(T, dtype=torch.float64, device=dev))
    return _TT[key]


def _interp_t(d, tab):
    import torch
    du, T = tab
    u = d / du
    j = torch.clamp(u.floor().long(), 0, len(T) - 2)
    f = u - j
    return T[j] + f * (T[j + 1] - T[j])


def _G_t(x, y):
    import torch
    ax, ay = x.abs(), y.abs()
    g1 = torch.where(ax > 0, x * torch.asinh(y / torch.where(ax > 0, ax, torch.ones_like(ax))), torch.zeros_like(x))
    g2 = torch.where(ay > 0, y * torch.asinh(x / torch.where(ay > 0, ay, torch.ones_like(ay))), torch.zeros_like(y))
    return g1 + g2


def _rect_potential_t(p, cq, wh):
    """proxy.rect_potential in torch (same formula)."""
    x1, x2 = cq[:, 0] - wh[:, 0] / 2 - p[:, 0], cq[:, 0] + wh[:, 0] / 2 - p[:, 0]
    y1, y2 = cq[:, 1] - wh[:, 1] / 2 - p[:, 1], cq[:, 1] + wh[:, 1] / 2 - p[:, 1]
    return (_G_t(x2, y2) - _G_t(x1, y2) - _G_t(x2, y1) + _G_t(x1, y1)) / (wh[:, 0] * wh[:, 1])


def _far_torch(x, y, tab, k, A, ar):
    import torch
    n = A.shape[0]
    for r0 in range(0, n, FAST["rows"]):
        r1 = min(r0 + FAST["rows"], n)
        d = torch.sqrt((x[r0:r1, None] - x[None, :]) ** 2 + (y[r0:r1, None] - y[None, :]) ** 2)
        corr = _interp_t(d, tab) if tab is not None else None
        d[ar[:r1 - r0], ar[:r1 - r0] + r0] = 1.0
        blk = 1.0 / d
        if corr is not None:
            blk += corr
        A[r0:r1] = blk / k
        del d, blk, corr


def gpu_fill(c, wh, diag, eps_r, near):
    """The dense MoM matrix of proxy._assemble (full symmetric, float64) on the device: far 1/d + image term (uniform-table
    interpolation), near pairs (d < 1.5 max side; candidates from proxy._near_pairs on the CPU) by the exact rectangle
    potential (+ image term), diagonal = diag (+ image term at 0); all divided by 4 pi eps0 eps_eff."""
    import torch
    dev = FAST["dev"]
    n = len(c)
    k = 4 * np.pi * P.EPS0_FF_PER_UM * (eps_r + 1) / 2
    tab = _tables(eps_r, dev)
    ct = torch.as_tensor(np.ascontiguousarray(c), dtype=torch.float64, device=dev)
    x, y = ct[:, 0], ct[:, 1]
    A = torch.empty((n, n), dtype=torch.float64, device=dev)
    _far_torch(x, y, tab, k, A, torch.arange(min(FAST["rows"], n), device=dev))
    nm = _NEAR.get(_CUR[0]) if _fmain() else None
    if nm is not None and nm[0].shape == c.shape and np.array_equal(nm[0], c) and np.array_equal(nm[1], wh):
        ii, jj = nm[2], nm[3]
    else:
        ii, jj = P._near_pairs(c, wh.max(1))
    if len(ii):
        ti, tj = torch.as_tensor(ii, device=dev), torch.as_tensor(jj, device=dev)
        wt = torch.as_tensor(np.ascontiguousarray(wh), dtype=torch.float64, device=dev)
        if near is P.rect_potential:
            v = 0.5 * (_rect_potential_t(ct[ti], ct[tj], wt[tj]) + _rect_potential_t(ct[tj], ct[ti], wt[ti])) / k
        else:
            v = torch.as_tensor(0.5 * (near(c[ii], c[jj], wh[jj]) + near(c[jj], c[ii], wh[ii])) / k, device=dev)
        if tab is not None:
            v = v + _interp_t(torch.sqrt(((ct[ti] - ct[tj]) ** 2).sum(1)), tab) / k
        A[ti, tj] = v
        A[tj, ti] = v
    img0 = P._image_correction(np.zeros(1), eps_r)
    dg = diag / k if img0 is None else (diag + img0[0]) / k
    ia = torch.arange(n, device=dev)
    A[ia, ia] = torch.as_tensor(dg, dtype=torch.float64, device=dev)
    return A


class _NoRoom(RuntimeError):
    """The free device memory does not hold this window (another process uses the GPU)."""


_GPU = dict(off=False, inside=False, fd=None, pid=0, held=False, dead=False)


def _gpu_oom(e) -> bool:
    import torch
    oom = (_NoRoom, getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError))
    return isinstance(e, oom) or (isinstance(e, RuntimeError) and "out of memory" in str(e))


def _gpu_error(e) -> bool:
    if _gpu_oom(e):
        return True
    m = str(e)
    return isinstance(e, RuntimeError) and any(t in m for t in ("CUDA", "cuda", "CUBLAS", "cuSOLVER", "cusolver"))


def _gpu_need(n) -> int:
    """Device bytes of one dense window: the matrix and its factor (float64) plus the fill's row blocks."""
    return 16 * n * n + 32 * FAST["rows"] * n + (256 << 20)


def _gpu_cap(total) -> int:
    """Largest dense window the device holds (whole memory less 2 GiB)."""
    n = int(np.sqrt(max(0, total - (2 << 30) - (256 << 20)) / 16))
    while n > 0 and _gpu_need(n) > total - (2 << 30):
        n -= 256
    return max(0, n)


def _glock_path(idx) -> str:
    return os.path.join(tempfile.gettempdir(), f"tlsq_prior_gpu{idx}_{os.getuid()}.lock")


def _gpu_key(torch, idx) -> str:
    """The physical device (its UUID, else the index): processes that see different GPUs do not share a lock."""
    import re
    try:
        u = re.sub(r"[^0-9A-Za-z-]", "", str(torch.cuda.get_device_properties(idx).uuid))
    except Exception:  # noqa: BLE001
        u = ""
    return u or str(idx)


def _glock():
    """One dense window on a device at a time across this user's processes (level workers and batch workers share the GPU);
    a lock file that cannot be opened or locked, or a lock not free within FAST['lock_wait'] seconds: no lock (the
    free-memory check and the CPU fallback still apply)."""
    import fcntl
    if _GPU["held"]:
        return
    if _GPU["pid"] != os.getpid():
        import torch
        dev = torch.device(FAST["dev"])
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        try:
            fd = open(_glock_path(_gpu_key(torch, idx)), "a")
        except OSError:
            fd = None
        _GPU.update(fd=fd, pid=os.getpid())
    t_end = time.monotonic() + FAST["lock_wait"]
    while _GPU["fd"] is not None:  # bounded: after lock_wait seconds the window goes ahead without the lock
        try:
            fcntl.flock(_GPU["fd"], fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() > t_end:
                _count("gpu_nolock")
                break
            time.sleep(0.05)
        except OSError:
            break
    _GPU["held"] = True


def _gpu_forked():
    """A forked child: close its copy of the lock file (the parent's lock is not released) and take no lock of its own, so
    a child that outlives its parent never holds the device lock."""
    fd = _GPU["fd"]
    _GPU.update(fd=None, pid=0, held=False)
    if fd is not None:
        try:
            fd.close()
        except OSError:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_gpu_forked)


def _gempty():
    """The device cache back to the driver at the end of a level (another process may want the GPU between requests)."""
    try:
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _gunlock(force=False):
    """Let the next window in. While this process runs a level on its meshing pool (large layouts), its cached device memory
    is kept between windows unless it holds more than an eighth of the device, and freed at the level's end (an empty_cache
    per window cost 4.7 s of the 100-qubit chip on the GH200). Otherwise (batch workers, small layouts) it is freed after
    every window, so a process sharing the GPU never finds less room because of another one's idle cache."""
    if not _GPU["held"]:
        return
    import fcntl
    try:
        import torch
        try:
            dev = torch.device(FAST["dev"])
            keep = (not force and bool(_RUN.get("ex"))
                    and torch.cuda.memory_reserved(dev) <= torch.cuda.get_device_properties(dev).total_memory // 8)
        except Exception:  # noqa: BLE001
            keep = False
        if not keep:
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  (a sticky CUDA error raises here too: the lock is released all the same)
        pass
    finally:
        if _GPU["fd"] is not None:
            try:
                fcntl.flock(_GPU["fd"], fcntl.LOCK_UN)
            except OSError:
                pass
        _GPU["held"] = False


@contextlib.contextmanager
def _cusolver():
    """cuSOLVER for the device factorisations, only while they run (the process's own setting is left as it was)."""
    import torch
    old = torch.backends.cuda.preferred_linalg_library()
    torch.backends.cuda.preferred_linalg_library("cusolver")
    try:
        yield
    finally:
        torch.backends.cuda.preferred_linalg_library(old)


def _gpu_guard(fn):
    """A window solve as 0.5.3's CUDA default (dense up to its 60,000 panels: the same attempts whatever the device holds),
    each dense window on the device; a window larger than the device holds, a device out-of-memory or a CUDA error solves
    the window again from the start by the CPU path (dense up to the CPU size, the H-matrix above). Any CUDA error other
    than out-of-memory turns the device off for the rest of the process (the context may be unusable)."""
    def g(*a, **kw):
        if not _fmain() or _GPU["inside"] or _GPU["dead"]:
            return fn(*a, **kw)
        old = P.DENSE_MAX
        _GPU["inside"] = True
        try:
            P.DENSE_MAX = max(old, CFG["gpu_dense_max"])
            try:
                return fn(*a, **kw)
            except Exception as e:  # noqa: BLE001
                if not _gpu_error(e):
                    raise
                _count("gpu_fallback")
                FAST["gpu_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                if not _gpu_oom(e):
                    _count("gpu_off")
                    _GPU["dead"] = STATE["fast_note"] = (f"CUDA solver off ({FAST['gpu_error'][:160]}); the CPU path for the "
                                                         "rest of the process")
            finally:
                _gunlock(force=True)
            P.DENSE_MAX, _GPU["off"] = old, True
            try:
                return fn(*a, **kw)
            finally:
                _GPU["off"] = False
        finally:
            P.DENSE_MAX = old
            _GPU["inside"] = False
            _gunlock()
    g.__wrapped__ = fn
    return g


def gpu_solve(A: _GDev, B, free=False):
    """Cholesky solve of the device matrix with B (numpy); LinAlgError if not positive definite (as the CPU solve), the
    matrix freed first if free."""
    import torch
    t = A.t
    Bt = torch.as_tensor(np.ascontiguousarray(B), dtype=torch.float64, device=t.device)
    with _cusolver():
        L, info = torch.linalg.cholesky_ex(t)
        if int(info) > 0:
            del L, Bt, t
            if free:  # nothing else reads the matrix (all-RHS solve): free it and let the next window in before the re-mesh
                A.t = None
                _gunlock()
            raise np.linalg.LinAlgError("not positive definite (device Cholesky)")
        out = torch.cholesky_solve(Bt, L).cpu().numpy()
    A.t = None
    del L, Bt, t
    _gunlock()
    return out


def indef_solve(A: _GDev, B):
    """Not positive definite (12,000 panels or fewer): partial-pivot LU on the device (getrf / getrs); a singular pivot or a
    non-finite solution falls back to the host LDL^T, as 0.5.3."""
    import torch
    t = A.t
    Bt = torch.as_tensor(np.ascontiguousarray(B), dtype=torch.float64, device=t.device)
    with _cusolver():
        LU, piv, info = torch.linalg.lu_factor_ex(t)
        ok = int(info) == 0
        X = torch.linalg.lu_solve(LU, piv, Bt) if ok else None
    del LU, piv
    if ok:
        out = X.cpu().numpy()
        if np.isfinite(out).all():
            A.t = None
            del X, Bt, t
            _gunlock()
            return out
    from scipy.linalg import solve
    H = A.t.cpu().numpy()
    A.t = None
    del X, Bt, t
    _gunlock()
    return solve(H, B, lower=True, assume_a="sym", overwrite_a=True, check_finite=False)


def _g_assemble(c, wh, diag, eps_r, near):
    n = len(c)
    if _fmain() and _GPU["inside"] and not _GPU["off"] and n >= FAST["gpu_min"]:
        import torch
        if n > FAST["x_max"]:
            raise _NoRoom(f"{n} panels: more than the device holds ({FAST['x_max']})")
        _glock()
        if _gpu_need(n) > torch.cuda.mem_get_info(torch.device(FAST["dev"]))[0]:
            torch.cuda.empty_cache()
            if _gpu_need(n) > torch.cuda.mem_get_info(torch.device(FAST["dev"]))[0]:
                raise _NoRoom(f"{n} panels: the free device memory does not hold the window")
        _count("gpu_windows")
        return _GDev(gpu_fill(c, wh, diag, eps_r, near), n)
    return _FPREV["assemble"](c, wh, diag, eps_r, near)


def _g_chol_solve(A, B):
    if isinstance(A, _GDev):
        return gpu_solve(A, B, free=True)
    return _FPREV["chol_solve"](A, B)


def _g_sym_solve(A, B):
    if isinstance(A, _GDev):
        if A.n > FROZEN_DENSE_MAX:  # as 0.5.3's GPU _sym_solve: an indefinite window above 12,000 panels raises (refined)
            return gpu_solve(A, B, free=True)
        try:
            return gpu_solve(A, B)
        except np.linalg.LinAlgError:  # as the CPU _sym_solve: the indefinite system by a direct solve
            return indef_solve(A, B)
    return _FPREV["sym_solve"](A, B)


def _win_key(G, conds, core):
    return id(G), tuple(map(id, conds)), tuple(int(i) for i in core)


def _g_lite_window(G, conds, core, *a, **kw):
    v = _MEMO_WIN.get(_win_key(G, conds, core))
    if v is not None and v[0] is G and all(x is y for x, y in zip(v[1], conds)):
        return v[2]
    return _FPREV["lite_window"](G, conds, core, *a, **kw)


def _g_lite_mesh(metals, h, budget, n_core=0, levels=()):
    v = _MEMO_MESH.get(id(metals))
    if v is not None and v[0] is metals and v[1] == (float(h), float(budget), int(n_core), tuple(levels)):
        del _MEMO_MESH[id(metals)]
        return tuple(x.copy() if isinstance(x, np.ndarray) else x for x in v[2])
    return _FPREV["lite_mesh"](metals, h, budget, n_core, levels)


def _g_clear():
    _MEMO_WIN.clear()
    _MEMO_MESH.clear()
    _NEAR.clear()
    _CUR[0] = None


def _g_primed_job(k, metals, halo, args, mesh, near=None):
    """The installed window job of window k with its window and first mesh already built (memo entries live only for this
    job: they hold the geometry, so no id is reused while they live)."""
    L = F._LITE
    _MEMO_WIN[_win_key(L["G"], L["conds"], L["cores"][k])] = (L["G"], tuple(L["conds"]), (metals, halo))
    _MEMO_MESH[id(metals)] = (metals, args, mesh)
    if near is not None:
        _NEAR[int(k)] = (mesh[0], mesh[1], near[0], near[1])
        _CUR[0] = int(k)
    try:
        return _FPREV["lite_job"](k)
    finally:
        _g_clear()


def _prep(k):
    """Worker: window k built and meshed as the window job's first attempt; windows outside [gpu_min, x_max] panels (all of
    them once the device is off) are solved here by the CPU path."""
    import shapely
    L = F._LITE
    t0 = time.perf_counter()
    core = L["cores"][k]
    metals, halo = _FPREV["lite_window"](L["G"], L["conds"], core, L["R_g"], L["margin"], L["fill_um"], L["tree"], L["etched"])
    t_build = time.perf_counter() - t0
    bx = shapely.bounds(metals[0])
    h = max(L["h"], max(bx[2] - bx[0], bx[3] - bx[1]) / 4096)
    budget = L["budget"]
    if F.LITE_WINDOW_PPG[0]:
        h, budget = L["gap"] / F.LITE_WINDOW_PPG[0], np.inf
    t1 = time.perf_counter()
    mesh = _FPREV["lite_mesh"](metals, h, budget, len(core), L["levels"])
    t_mesh = time.perf_counter() - t1
    n = len(mesh[0])
    args = (float(h), float(budget), int(len(core)), tuple(L["levels"]))
    if not _GPU["dead"] and FAST["gpu_min"] <= n <= FAST["x_max"]:
        t2 = time.perf_counter()
        near = P._near_pairs(mesh[0], mesh[1].max(1))
        return "mesh", k, metals, halo, args, mesh, t_build, t_mesh + (time.perf_counter() - t2), near
    out = _g_primed_job(k, metals, halo, args, mesh)
    out[3]["build_s"] = t_build
    out[3]["mesh_s"] += t_mesh
    return "done", k, out


def _g_child_init(threads):
    _fast_child_init()
    _set_threads(threads)


def _g_drop():
    if _RUN:
        _RUN["ex"].shutdown(wait=False, cancel_futures=True)
        _RUN.clear()
    _g_clear()


def _g_lite_job(k):
    """Window k: meshed ahead on the forked workers (all windows of the level at once), solved here (dense on the device)."""
    if not _fmain():
        return _FPREV["lite_job"](k)
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    key = _plan_key(F._LITE) + (F._LITE["h"],)
    K = len(F._LITE["cores"])
    if k == 0 or _RUN.get("key") != key or (_GPU["dead"] and _RUN.get("dead") is False):
        rest = k != 0 and _RUN.get("key") == key  # the device went off during this level: its other windows on the workers
        _g_drop()
        # meshing workers for the device: GPU_POOL at most (each fork of this process costs ~56 ms; on the GH200 chip 24
        # workers keep the device fed: prior 35.6 s with 71, 29.4 s with 24); workers that solve (device off): every CPU
        nw = _pool_size(K - k, max(1, STATE["cpus"] - 1 if _GPU["dead"] else min(STATE["cpus"] - 1, GPU_POOL)))
        if (k != 0 and not rest) or not _can_fork(nw, len(F._LITE["conds"])):  # no run of this plan (or no pool): here
            return _FPREV["lite_job"](k)
        ex = None
        try:
            t = _fork_threads(max(1, STATE["cpus"] // nw)) if _GPU["dead"] else 1  # workers that solve: CPUs // workers each
            ex = ProcessPoolExecutor(nw, mp_context=get_context("fork"), initializer=_g_child_init, initargs=(t,))
            fut = {j: ex.submit(_prep, j) for j in range(k, K)}
        except Exception:  # noqa: BLE001  (no pool: a fork refused for memory or processes) every window in this process
            _count("pool_fallback")
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
            return _FPREV["lite_job"](k)
        _RUN.update(ex=ex, K=K, key=key, fut=fut, dead=bool(_GPU["dead"]))
    try:
        r = _RUN["fut"].pop(k).result()
    except Exception:  # noqa: BLE001  (the pool broke: a worker killed, out of memory) this window and the rest here
        _count("pool_fallback")
        _g_drop()
        return _FPREV["lite_job"](k)
    except BaseException:
        _g_drop()
        raise
    if r[0] == "done":
        out = r[2]
    else:
        _, _, metals, halo, args, mesh, t_build, t_mesh, near = r
        out = _g_primed_job(k, metals, halo, args, mesh, near)
        out[3]["build_s"] = t_build
        out[3]["mesh_s"] += t_mesh
    if not _RUN["fut"]:
        _RUN["ex"].shutdown(wait=True)
        _RUN.clear()
        _gempty()
    return out


def _g_warm():
    """CUDA context, cuSOLVER handle and the kernels used (once per process)."""
    import torch
    rng = np.random.default_rng(0)
    c = rng.random((600, 2)) * 100
    wh = np.full((600, 2), 0.5)
    try:
        gpu_solve(_GDev(gpu_fill(c, wh, P.rect_self(wh[:, 0], wh[:, 1]), 11.45, P.rect_potential), 600), np.ones((600, 2)))
        torch.cuda.synchronize()
    finally:
        _gunlock()


def _fast_install(arm, register):
    """Install arm (FAST_ARMS) on the bound modules; register(undo) is called before anything is patched, so a failure
    part-way (the GPU warm-up) unwinds in full."""
    from . import priorv2 as PV2
    FAST.update(FAST_ARMS[arm])
    undo = []
    gpu0 = STATE["gpu"]

    def put(mod, name, val):
        undo.append((mod, name, getattr(mod, name)))
        setattr(mod, name, val)

    def uninstall_fast():
        _p2_drop()
        for mod, nm, old in reversed(undo):
            setattr(mod, nm, old)
        undo.clear()
        STATE["gpu"] = gpu0  # a reinstall (the CPU solver after a failed GPU start) replaces 0.5.3's gpu component again
        _MEMO.clear()
        _FPREV.clear()
        _FAST_MAIN[0] = 0
        _GPU.update(off=False, inside=False)
        FAST.update(cpu_indef=None, bpcg=False, refgap=False, memo=False, pool2=False, gpu=False, x_max=60000, gpu_error=None)
    register(uninstall_fast)
    _FAST_MAIN[0] = os.getpid()
    if STATE["gpu"]:  # fastprior_pkg's own GPU component is replaced by (ii), and off under (i)
        put(P, "_assemble", _ORIG["assemble"])
        put(P, "DENSE_MAX", _ORIG["dense_max"])
        STATE["gpu"] = False
    if FAST["cpu_indef"] or FAST["bpcg"]:
        _FPREV["pv2_solve"] = PV2._solve
        put(PV2, "_solve", _pv2_solve)
    if FAST["bpcg"]:
        _FPREV["mom_fast"] = P.mom_solve_fast
        put(P, "mom_solve_fast", _mom_fast_bpcg)
    if FAST["refgap"]:
        _FPREV["ref_gap"] = FL.ref_gap
        put(FL, "ref_gap", ref_gap_tree)
    if FAST["memo"]:  # (dipole_far is not memoised: the far-field patch swaps it in and out on every formula_prior call)
        for nm in ("canonical_frames", "pocket_ids", "formula_prior"):
            put(F, nm, _memo(nm, getattr(F, nm), _key_gen))
        put(F, "gap_of", _memo("gap_of", F.gap_of, _key_metals))
        put(F, "_gap_size", _memo("gap_size", F._gap_size, _key_metals))
        put(FL, "ref_gap", _memo("ref_gap", FL.ref_gap, _key_metals))
    if FAST["pool2"]:
        _P2["job"] = F._lite_job
        put(F, "_lite_job", _p2_lite_job)
    if FAST["gpu"]:
        import torch
        dev = torch.device(FAST["dev"])
        FAST["x_max"] = min(FAST["x_max"], _gpu_cap(torch.cuda.get_device_properties(dev).total_memory))
        _FPREV.update(assemble=P._assemble, chol_solve=P._chol_solve, sym_solve=F._sym_solve, lite_job=F._lite_job,
                      lite_window=F._lite_window, lite_mesh=F._lite_mesh)
        for mod, nm, fn in ((P, "_assemble", _g_assemble), (P, "_chol_solve", _g_chol_solve), (F, "_sym_solve", _g_sym_solve),
                            (F, "_lite_job", _g_lite_job), (F, "_lite_window", _g_lite_window), (F, "_lite_mesh", _g_lite_mesh),
                            (F, "_window_solve", _gpu_guard(F._window_solve)), (FL, "_solve", _gpu_guard(FL._solve))):
            put(mod, nm, fn)
        _g_warm()
    return uninstall_fast


# ------------------------------------------------------------------------------------------------ install


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def resolve(mode=None, components=None) -> tuple:
    if components is not None:
        bad = set(components) - set(COMPONENTS)
        if bad:
            raise ValueError(f"unknown components {sorted(bad)}; known {COMPONENTS}")
        return tuple(c for c in COMPONENTS if c in components)
    mode = mode or os.environ.get("TLSQ_PRIOR_MODE", "exact")
    if mode not in ("exact", "exact_compiled", "certified", "frozen"):
        raise ValueError(f"mode {mode!r}")
    if mode == "frozen":
        return ()
    comps = ["fv", "parallel", "hmat_vec"]
    if _gpu_available():
        comps.append("gpu")
    if MIXED_GATED:
        comps.append("mixed")
    if mode in ("exact_compiled", "certified"):
        comps.append("compiled")
    if mode == "certified":
        comps.append("ritz")
    return tuple(c for c in COMPONENTS if c in comps)


def install(mode=None, components=None, workers=None, cpus=None, target="auto", blas_threads="auto", value_patch=None,
            warm=True, **cfg):
    """Install the components (mode 'exact' / 'certified' / 'frozen', or an explicit component list) on the frozen
    vendor modules. workers: window workers (default TLSQ_PRIOR_WORKERS, else CPUs); cpus: default detect_cpus();
    blas_threads='auto': this process's BLAS / numba / pool threads = CPUs (None leaves them alone)."""
    uninstall()
    bind(target)
    CFG.update(cfg)
    comps = resolve(mode, components)
    STATE["mode"] = mode or ("explicit" if components is not None else os.environ.get("TLSQ_PRIOR_MODE", "exact"))
    STATE["components"] = comps
    STATE["cpus"] = int(cpus) if cpus else detect_cpus()
    w = workers if workers is not None else os.environ.get("TLSQ_PRIOR_WORKERS")
    # default (A5): serial windows with all threads; forked windows only for certified (measured faster there)
    STATE["workers"] = max(1, int(w)) if w is not None else (STATE["cpus"] if "ritz" in comps else 1)
    if "parallel" not in comps:
        STATE["workers"] = 1
    if sys.platform == "darwin" and STATE["workers"] > 1:  # Accelerate (BLAS) crashes in forked children: never fork on macOS
        STATE["workers"] = 1
        STATE["parallel_off"] = "darwin: the vendor's window pool forks and Accelerate is not fork-safe"
    STATE["gpu"] = "gpu" in comps
    _ORIG.update(window_solve=F._window_solve, loc_solve=FL._solve, micro_mom=F.micro_mom, lite_job=F._lite_job,
                 micro_mom_loc=FL.micro_mom_loc, mom_solve_fast=P.mom_solve_fast, assemble=P._assemble,
                 chol_solve=P._chol_solve, sym_solve=F._sym_solve, dense_max=P.DENSE_MAX, num_threads=P.NUM_THREADS)
    _ORIG["micro_mom_sig"] = inspect.signature(F.micro_mom)
    if blas_threads == "auto":
        _set_threads(STATE["cpus"])
    elif blas_threads:
        _set_threads(int(blas_threads))
    if "fv" in comps:
        F._window_solve = fv_window_solve
    F.micro_mom = _micro_mom
    F._lite_job = _lite_job
    _PARENT[0] = os.getpid()
    _CHILD[0] = False
    if "hmat_vec" in comps:
        _ORIG.update({"Kernel.__init__": P._Kernel.__init__, "Kernel.row": P._Kernel.row, "Kernel.block": P._Kernel.block, "aca": P._aca})
        P._Kernel.__init__, P._Kernel.row, P._Kernel.block, P._aca = _hv_kernel_init, _hv_row, _hv_block, _hv_aca
        P.mom_solve_fast = _hv_mom_solve_fast
    if "compiled" in comps:
        P.mom_solve_fast = _mom_solve_fast
        if warm:
            warmup()
    if "gpu" in comps:
        P._assemble = _gpu_assemble
        P.DENSE_MAX = CFG["gpu_dense_max"]
    if "gpu" in comps or "mixed" in comps:
        P._chol_solve = _chol_solve
        F._sym_solve = _sym_solve
    if "ritz" in comps:
        F._window_solve = ritz_window_solve
        FL._solve = ritz_loc_solve
        FL.micro_mom_loc = _micro_mom_loc
        if warm:
            warmup()
    if value_patch is not None:
        _UNDO.append(value_patch(F, P, FL))
        STATE["value_patch"] = getattr(value_patch, "__name__", str(value_patch))
    arm = fast_arm() if comps and "ritz" not in comps and STATE["target"] == "geomgnn" else None
    STATE["fast_note"] = (_GPU["dead"] or None) if arm else None
    if arm:
        STATE["workers"] = 1  # the fast solver runs its own window pool: TLSQ_PRIOR_WORKERS sets its size (1: none)
        FAST["pool_workers"] = max(1, int(w)) if w is not None else None
        try:
            _fast_install(arm, _UNDO.append)
        except Exception as e:  # noqa: BLE001  (the GPU warm-up failed: unwind it, then the CPU solver)
            if arm != "g60LU":
                raise
            _UNDO.pop()()
            _GPU["dead"] = STATE["fast_note"] = f"CUDA solver off ({type(e).__name__}: {str(e)[:160]}); CPU solver instead"
            arm = "eB"
            _fast_install(arm, _UNDO.append)
        if STATE["gpu"] is False:  # the 0.5.3 gpu component is replaced by the fast solver
            STATE["components"] = tuple(c for c in STATE["components"] if c != "gpu")
    STATE["fast"] = arm
    return dict(STATE)


def uninstall() -> None:
    for u in reversed(_UNDO):
        if callable(u):
            u()
    _UNDO.clear()
    if _ORIG:
        F._window_solve, FL._solve, F.micro_mom, F._lite_job = (_ORIG["window_solve"], _ORIG["loc_solve"], _ORIG["micro_mom"],
                                                               _ORIG["lite_job"])
        FL.micro_mom_loc, P.mom_solve_fast, P._assemble = _ORIG["micro_mom_loc"], _ORIG["mom_solve_fast"], _ORIG["assemble"]
        P._chol_solve, F._sym_solve, P.DENSE_MAX = _ORIG["chol_solve"], _ORIG["sym_solve"], _ORIG["dense_max"]
        P.NUM_THREADS = _ORIG["num_threads"]
        if "aca" in _ORIG:
            P._Kernel.__init__, P._Kernel.row, P._Kernel.block, P._aca = (_ORIG["Kernel.__init__"], _ORIG["Kernel.row"],
                                                                          _ORIG["Kernel.block"], _ORIG["aca"])
        _ORIG.clear()
    for tp in _TP:
        try:
            tp.restore_original_limits()
        except Exception:  # noqa: BLE001
            pass
    _TP.clear()
    STATE.update(mode=None, components=(), workers=1, gpu=False, value_patch=None, parallel_off=None, fast=None, fast_note=None)
    FAST["pool_workers"] = None


@contextlib.contextmanager
def installed(**kw):
    install(**kw)
    try:
        yield dict(STATE)
    finally:
        uninstall()


def warmup() -> float:
    """Compile / load the numba kernels (first call per process; cached on disk afterwards). Returns seconds."""
    t = time.perf_counter()
    rng = np.random.default_rng(0)
    c = rng.random((600, 2)) * 100
    H = HFar(c, leaf=64)
    H(np.ones((600, 2)))
    Y = np.empty((600, 1))
    _numba()["far"](c[:, 0].copy(), c[:, 1].copy(), np.ones((1, 600)), Y)
    return time.perf_counter() - t


def status() -> dict:
    return dict(STATE, cfg=dict(CFG), mixed_gated=MIXED_GATED, frozen_dense_max=FROZEN_DENSE_MAX)
