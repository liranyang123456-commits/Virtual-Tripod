import cv2
import numpy as np
import h5py

M = "/data/datasets/midair/Kite_training/cloudy"
d = cv2.imread(f"{M}/depth/trajectory_3000/000000.PNG", cv2.IMREAD_UNCHANGED)
print("depth:", d.shape, d.dtype, "min/max", d.min(), d.max())
c = cv2.imread(f"{M}/color_left/trajectory_3000/000000.JPEG")
print("color:", None if c is None else (c.shape, c.dtype))
h = h5py.File(f"{M}/sensor_records.hdf5", "r")
ks = list(h.keys())
print("hdf5 top keys:", ks[:8])
g = h[ks[0]]
print("traj", ks[0], "sub:", list(g.keys())[:12])
for k in list(g.keys())[:12]:
    it = g[k]
    if isinstance(it, h5py.Group):
        print(" ", k, "->", list(it.keys())[:10])
    else:
        print(" ", k, it.shape, it.dtype)
# coords likely per-frame pose
for cand in ("coords", "coords_per_frame", "pose", "poses"):
    def look(name, obj):
        pass
    def find(gg, pre=""):
        for kk in gg:
            if cand in kk.lower():
                it = gg[kk]
                print("FOUND", pre + kk,
                      it.shape if hasattr(it, "shape") else "",
                      it.dtype if hasattr(it, "dtype") else "")
                if hasattr(it, "shape") and it.size and it.size < 200:
                    print(" sample:", np.array(it)[:3])
                return True
            if isinstance(gg[kk], h5py.Group) and find(gg[kk], pre + kk + "/"):
                return True
        return False
    if find(g):
        break
