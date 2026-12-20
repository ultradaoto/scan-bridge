"""Run stitch_scans.main but start scan2 from a hand-checked pose (inside/outside flip) instead of its global search."""
from pathlib import Path
import sys, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stitch_scans as st
T0 = np.load(sys.argv.pop(1))
if np.linalg.det(T0[:3, :3]) < 0:
    sys.exit("start pose is a mirror image (det < 0); build it from right-handed axes")
def register_pair(src, tgt, v, args):
    T = st.icp_levels(src, tgt, T0, [(0.5 * v, 0.75 * v, 60), (0.3, 0.45, 80)])
    fit, rmse, cost = st.fit_quality(src, tgt, T, 0.5 * v, 0.75 * v)
    return T, fit, rmse, "pose fixed by hand: outside scan flipped onto inside scan (long-axis flip)", cost, None
st.register_pair = register_pair
st.main()
