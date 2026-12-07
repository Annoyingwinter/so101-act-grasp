import sys
sys.path.insert(0, r'E:\arm\scripts')
import numpy as np
from locate_objects import camera_pose, backproject

Tb, ang, s = camera_pose()
print('joints', {k: round(v, 2) for k, v in ang.items()})
print('cam', Tb[:3, 3].round(4).tolist())
for name, u, v, r in [('ring', 213.0, 210.0, 169.7), ('cyl', 567.0, 270.6, 96.4)]:
    P = backproject(Tb, u, v)
    Px = backproject(Tb, u + r, v)
    Py = backproject(Tb, u, v + r)
    d = np.linalg.norm(Px - P) + np.linalg.norm(Py - P)
    print(name, 'xyz', P.round(4).tolist(), 'diam_mm', round(float(d) * 1000, 1))
