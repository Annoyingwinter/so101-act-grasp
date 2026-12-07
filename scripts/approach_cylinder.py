import time

import requests

B = "http://127.0.0.1:8765"
KEYS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def st():
    return requests.get(f"{B}/api/state", timeout=5).json()["present"]


def move(**kw):
    s = st()
    t = {k: float(s[k]) for k in KEYS}
    t.update(kw)
    requests.post(f"{B}/api/target", json={"joints": t}, timeout=5)
    time.sleep(1.6)
    p = st()
    err = max(abs(float(p[k]) - float(v)) for k, v in kw.items())
    print({k: round(float(p[k]), 1) for k in KEYS}, "err", round(err, 1), flush=True)
    return err


steps = [
    {"elbow_flex": 51.3},
    {"elbow_flex": 58.3},
    {"elbow_flex": 64.5},
    {"wrist_flex": 68.0},
    {"wrist_flex": 61.0},
    {"wrist_flex": 54.0},
    {"wrist_flex": 47.0},
    {"wrist_flex": 40.0},
    {"wrist_flex": 33.0},
    {"wrist_flex": 26.1},
    {"shoulder_lift": -43.2},
    {"shoulder_lift": -39.3},
]
for i, s in enumerate(steps):
    err = move(**s)
    if err > 5:
        print("STEP FAIL", i, s, "err", err)
        break
print("done")
