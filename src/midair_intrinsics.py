import numpy as np
import h5py

M = "/data/datasets/midair/Kite_training/cloudy"
h = h5py.File(f"{M}/sensor_records.hdf5", "r")
g = h["trajectory_3000"]
cam = g["camera_data"]["color_left"]
print("color_left attrs:", dict(cam.attrs))
gt = g["groundtruth"]
for k in ("attitude", "position", "angular_velocity"):
    it = gt[k]
    print(k, it.shape, it.dtype)
    print("  first:", np.array(it)[0])
# timestamps?
for k in ("camera_data",):
    print("camera_data attrs:", dict(g[k].attrs))
if "time" in g:
    print("time:", g["time"].shape)
for k in list(g["camera_data"]["color_left"].keys())[:5]:
    print("cam field:", k)
if "timestamps" in g:
    print("timestamps:", g["timestamps"].shape)
