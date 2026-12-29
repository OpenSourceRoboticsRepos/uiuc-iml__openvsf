"""Headless replication demo of OpenVSF; prints [demo] RESULT: PASS or FAIL. No training."""
import json
import os
import subprocess  # nosec B404
import sys
import tempfile
import time
import traceback

import numpy as np

import common as C
import estimate
import forward
import scripts_check

TESTS = ["diag_ekf", "observation_model", "point_vsf", "punyo_dense_force", "punyo_pressure_sensor",
         "recursive_estimator"]


def main():
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    res, raw, verdict, t0 = {}, {}, {}, time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"]  # nosec B603
                       + [f"tests/test_{t}.py" for t in TESTS], cwd=C.ROOT, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, check=False)
    with open(out + "/pytest.log", "w", encoding="utf-8") as fh:
        fh.write(r.stdout)
    res["A_pytest"] = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED") or " passed" in ln]
    verdict["A"] = r.returncode == 0
    for part, fn in (("BC", lambda: forward.run(res, raw)[0]), ("E", lambda: scripts_check.run(res, out)),
                     ("D", lambda: estimate.run(res, raw))):
        try:
            verdict.update(fn())
        except Exception:  # keep the other parts running, the failure is reported
            traceback.print_exc()
            verdict[part] = False
        np.savez_compressed(out + "/raw.npz", **raw)
        with open(out + "/results.json", "w", encoding="utf-8") as fh:
            json.dump({"verdict": verdict, "results": res}, fh, indent=1)
        print(f"[demo] {part} done at {time.time() - t0:.0f} s", flush=True)
    for k, v in res.items():
        if k != "D":
            print(f"[demo] {k}: {v}")
    print("[demo] parts:", verdict)
    print("[demo] RESULT:", "PASS" if all(verdict.values()) else "FAIL")
    return 0 if all(verdict.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
