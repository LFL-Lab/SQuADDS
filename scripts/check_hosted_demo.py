"""Daily check of the hosted QCap demo and the SQuADDS ML API (.github/workflows/hosted-demo-health.yml).

Checks that the API Space runs, that QCap predicts the bundled example as it should, that the demo at /demo loads, and that the
demo link printed in the paper (and the demo's old address) still send people there. Prints one line per check and writes the
failures to the file named by the first argument (empty when all pass). Standard library only.
"""

import json
import sys
import time
import urllib.error
import urllib.request
import uuid

SPACE = "SQuADDS/squadds-ml-inference-api"
BASE = "https://squadds-squadds-ml-inference-api.hf.space"
FILES = f"https://huggingface.co/spaces/{SPACE}/resolve/main"
TARGET = f"{BASE}/demo/"
REDIRECTS = ["SQuADDS/planar-capacitance", "shanto268/PlanarCapacitanceModel"]
DOWN = {"PAUSED", "STOPPED", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE", "DELETING"}


def get(url, timeout=60):
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "squadds-health-check"}), timeout=timeout
    ) as r:
        return r.status, r.read()


def post_file(url, name, data, request, timeout=300):
    b = uuid.uuid4().hex
    body = (
        (
            f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + data
        + (
            f'\r\n--{b}\r\nContent-Disposition: form-data; name="request"\r\n\r\n{json.dumps(request)}\r\n--{b}--\r\n'
        ).encode()
    )
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={b}", "User-Agent": "squadds-health-check"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def stage(space):
    return json.loads(get(f"https://huggingface.co/api/spaces/{space}")[1]).get("runtime", {}).get("stage")


def check_space():
    s = stage(SPACE)
    if s in DOWN:
        raise RuntimeError(f"the Space is {s}")
    return s


def check_health():
    t0, last = time.time(), None
    while time.time() - t0 < 900:  # a sleeping Space wakes on the first request and loads its models
        try:
            h = json.loads(get(f"{BASE}/v1/health")[1])
            if all(v == "ready" for v in h.get("models", {}).values()) and h.get("models"):
                return ", ".join(f"{k} {v}" for k, v in h["models"].items())
            last = h.get("models")
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            last = e
        time.sleep(20)
    raise RuntimeError(f"/v1/health not ready after 15 min: {last}")


def check_qcap():
    expected = json.loads(get(f"{FILES}/examples/qcap.json")[1])["response"]["outputs"]["matrix_fF"]
    gds = get(f"{FILES}/examples/interdigital.gds")[1]
    code, r = post_file(f"{BASE}/v1/models/qcap/predict", "interdigital.gds", gds, {"inputs": {}})
    got = r["outputs"]["matrix_fF"]
    worst = max(abs(g - e) / max(abs(e), 1e-9) for gr, er in zip(got, expected) for g, e in zip(gr, er))
    if worst > 1e-4:
        raise RuntimeError(f"QCap's matrix differs from the stored example by {worst:.2e} (relative)")
    return f"matrix matches the stored example (worst relative difference {worst:.1e})"


def check_demo():
    code, page = get(TARGET)
    if code != 200 or b"gradio" not in page.lower():
        raise RuntimeError(f"{TARGET} returned {code} without the Gradio app")
    return f"{TARGET} loads"


def check_redirect(space):
    page = get(f"https://huggingface.co/spaces/{space}/raw/main/index.html")[1].decode()
    if TARGET not in page:
        raise RuntimeError(f"{space} no longer points at {TARGET}")
    s = stage(space)
    if s in DOWN:
        raise RuntimeError(f"{space} is {s}")
    return f"points at the demo ({s})"


def main(out):
    checks = [
        ("API Space", check_space),
        ("API health", check_health),
        ("QCap prediction", check_qcap),
        ("demo page", check_demo),
    ]
    checks += [(f"redirect {s}", lambda s=s: check_redirect(s)) for s in REDIRECTS]
    failures = []
    for name, fn in checks:
        try:
            print(f"ok    {name}: {fn()}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {name}: {e}")
            failures.append(f"- **{name}**: {e}")
    with open(out, "w") as f:
        f.write("\n".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "health_failures.md"))
