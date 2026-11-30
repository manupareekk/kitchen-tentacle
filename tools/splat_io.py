import numpy as np
DT = np.dtype([('pos','<f4',3),('scale','<f4',3),('rgba','u1',4),('rot','u1',4)])
def load(path): return np.fromfile(path, dtype=DT)
def save(path, a): a.astype(DT).tofile(path)
