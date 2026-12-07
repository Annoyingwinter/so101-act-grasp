import csv, os, time
import requests

B = 'http://127.0.0.1:8765'
OUT = r'E:\arm\outputs\brain\teach_20261117.csv'
FLAG = r'E:\arm\outputs\brain\teach_stop.flag'
KEYS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']

if os.path.exists(FLAG):
    os.remove(FLAG)

t0 = time.time()
with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['t'] + KEYS)
    while time.time() - t0 < 120:
        if os.path.exists(FLAG):
            break
        try:
            s = requests.get(B + '/api/state', timeout=2).json()['present']
            w.writerow([round(time.time() - t0, 3)] + [round(float(s[k]), 2) for k in KEYS])
        except Exception:
            pass
        time.sleep(1 / 30)
print('done', round(time.time() - t0, 1))
