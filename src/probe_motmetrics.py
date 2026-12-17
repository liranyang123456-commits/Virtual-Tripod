#!/usr/bin/env python3
"""Introspect motmetrics accumulator event storage (Cython vs pure Python)."""
import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

import motmetrics as mm

print("motmetrics", mm.__version__, mm.__file__)
print("MOTAccumulator module:", mm.MOTAccumulator.__module__)
acc = mm.MOTAccumulator()
print("acc type", type(acc), "mro", [c.__name__ for c in type(acc).__mro__])
for f in (1, 2):
    acc.update([1, 2], [1, 2] if f == 1 else [1, 3],
               np.array([[0.1, 1.0], [1.0, 0.2]]), frameid=f)
print("events type:", type(acc.events))
r = repr(acc.events)
print("events repr[:700]:", r[:700])
print("public attrs:", [a for a in dir(acc) if not a.startswith("_")])
print("frame_ids:", getattr(acc, "frame_ids", None))
print("--- motevents:", getattr(acc, "motivevents", None))
s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches",
                                              "num_false_positives",
                                              "num_misses", "num_objects",
                                              "precision", "recall"],
                                name="x")
print("summary type", type(s))
print(s)
