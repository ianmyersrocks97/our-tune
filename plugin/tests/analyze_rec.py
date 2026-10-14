"""decode the two OBS recordings made by obs_probe.py (audio track 1) and compare pitch error vs C major"""
import json, os, sys
import av, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import errs

rec = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rec.json")))
for tag, path in rec.items():
    c = av.open(path)
    st = c.streams.audio[0]
    ch = []
    for fr in c.decode(st):
        a = fr.to_ndarray()
        ch.append(a.mean(0) if a.ndim > 1 and a.shape[0] <= 8 else a.ravel())
    x = np.concatenate(ch).astype(np.float32)
    sr = st.rate
    x = x[sr // 2:]  # skip start-up
    e = errs(x, sr)
    print(f"{tag:9s} sr {sr} len {len(x)/sr:.1f}s rms {np.sqrt((x**2).mean()):.4f}  cents-off-C-major mean {e.mean():.1f} median {np.median(e):.1f} (n={len(e)})")
