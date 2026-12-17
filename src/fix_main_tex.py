#!/usr/bin/env python3
"""Restore main.tex to its first complete copy (up to the first
\end{document}); guard against any leftover control characters."""
import io
import shutil
import sys

p = r"H:\ego-kitti\paper\main.tex"
s = io.open(p, encoding="utf-8", newline="").read()
end = "\\end{document}"
k = s.index(end) + len(end)
fixed = s[:k] + "\n"
shutil.copyfile(p, p + ".corrupt-bak")
io.open(p, "w", encoding="utf-8", newline="").write(fixed)
print(f"bytes {len(s)} -> {len(fixed)}; lines {fixed.count(chr(10))}; "
      f"end{{document}} x{fixed.count(end)}; "
      f"ctrl chars {sum(1 for c in fixed if ord(c) < 32 and c not in chr(9) + chr(10) + chr(13))}")
for probe in ("no aerial object-level", "tabcolsep}{4pt", "label{sec:e5}",
              "rather than the gate."):
    print(f"  has [{probe}]: {probe in fixed}")
