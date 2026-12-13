"""Start spawned worker processes without executing ``squadds/__init__.py`` (which imports the database and analysis stack).

``boot(fn, *args)`` returns ``(initializer, initargs)`` for a ``ProcessPoolExecutor``: the worker registers a bare ``squadds``
package module, then imports ``fn`` by name and calls ``fn(*args)``; at exit it undoes the prior stack (quiet shutdown). After
a CUDA error turned this process's GPU prior solver off, the workers start with ``TLSQ_PRIOR_GPU=0``. The worker functions and their arguments are unchanged.
"""

from __future__ import annotations

import os
import pickle
import sys

_PKG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 3))

_CODE = """
import importlib, os, pickle, sys, types
os.environ.update({env!r})
if "squadds" not in sys.modules:
    _m = types.ModuleType("squadds")
    _m.__path__ = [{pkg!r}]
    sys.modules["squadds"] = _m
_f = getattr(importlib.import_module({mod!r}), {name!r})
_f(*pickle.loads({blob!r}))


def _teardown():
    a = sys.modules.get("squadds.ml.capacitance._core.api")
    if a is not None and a._STATE.get("stack") is not None:
        try:
            a._teardown()
        except Exception:
            pass


import atexit
atexit.register(_teardown)
"""


def boot(fn, *args) -> tuple:
    fp = sys.modules.get("squadds.ml.capacitance._core.fastprior_pkg")
    dead = fp is not None and fp._GPU["dead"]  # a CUDA error in this process: the workers stay on the CPU
    env = {"TLSQ_PRIOR_GPU": "0"} if dead else {}
    code = _CODE.format(pkg=_PKG_DIR, mod=fn.__module__, name=fn.__name__, blob=pickle.dumps(args), env=env)
    return exec, (code, {})
