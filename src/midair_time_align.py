import glob

import numpy as np
import h5py

ROOT = "/data/datasets/midair/Kite_training/cloudy"
TRAJ = "trajectory_3000"
h = h5py.File(f"{ROOT}/sensor_records.hdf5", "r")
g = h[TRAJ]
cam = g["camera_data"]["color_left"]
print("color_left ds:", cam.shape, cam.dtype)
ts = np.array(cam)
print("first/last ts:", ts[0], ts[-1], "n:", len(ts))
print("attrs:", dict(cam.attrs))
# find time bases for groundtruth
for k in ("groundtruth",):
    gg = g[k]
    print(k, "attrs:", dict(gg.attrs))
    for kk in gg:
        print(" ", kk, gg[kk].shape, dict(gg[kk].attrs))
print("top-level keys:", list(g.keys()))
if "time" in g:
    print("time:", g["time"].shape, np.array(g["time"])[:3], np.array(g["time"])[-3:])
