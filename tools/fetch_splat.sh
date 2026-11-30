#!/usr/bin/env bash
# Download the public Mip-NeRF 360 "counter" 3DGS model (dylanebert/3dgs on Hugging Face), level it into
# the sim's z-up metric frame, and cut a compact copy for video mode.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p assets/splat
[ -f assets/splat/counter-7k.splat ] || curl -L -o assets/splat/counter-7k.splat \
  https://huggingface.co/datasets/dylanebert/3dgs/resolve/main/counter/counter-7k.splat
python3 tools/align_splat.py assets/splat/counter-7k.splat assets/splat/counter_aligned.splat assets/world.json
python3 - <<'PY'
import json, sys, numpy as np
sys.path.insert(0, 'tools'); import splat_io
a = splat_io.load('assets/splat/counter_aligned.splat'); w = json.load(open('assets/world.json'))
keep = (np.linalg.norm(a['pos'] - np.array([*w['stove']['pos'], 1.0]), axis=1) < 1.6) & (a['rgba'][:, 3] > 25)
splat_io.save('assets/splat/counter_video.splat', a[keep]); print('video splat', keep.sum())
PY
