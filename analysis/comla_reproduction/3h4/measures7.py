from common7 import *
from gain import K, D, scale
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
from collections import defaultdict
from multiprocessing import Pool

sl = slice(-8000, None)


def path7(g, t):
    if g == "B3":
        if t.startswith("G"):
            return Path(os.environ["R6"]) / (t[:2] + "_B3_" + t[-2:])
        return Path(os.environ["R5"]) / "B3" / ("B3_" + t)
    return Path(os.environ["R7"]) / g / (t if t.startswith("G") else "V23_" + t)


def tags7(t):
    if t.startswith("G"):
        return [t + "_11", t + "_00"]
    return [t, t[:2] + "00" if t.startswith("D") else "00"]


def mx(x):
    return np.max(abs(x))


def diff6(x):
    return np.diff(x, axis=0, prepend=x[:1]) * 1000


def rotation(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


def log(R):
    return np.degrees(Rotation.from_matrix(R).as_rotvec())


def logdata(p):
    return np.load(p / "raw/B3/closed_loop.npz")


def mv(a, x):
    return (a @ x[..., None])[..., 0]


def rms(x):
    return np.sqrt(np.sum(abs(x) ** 2) / len(x))


def rms1(x):
    return np.sqrt(np.mean(x * x))


def delay(x):
    return np.concatenate([x[:1] * 0, x[:-1]])


def hf(x):
    y = np.fft.rfft(x[sl], axis=0) / len(x[sl])
    y[1:-1] *= np.sqrt(2)
    return np.linalg.norm(y[160:])


def batch(fn, jobs, count):
    with Pool(min(int(os.environ["WORKERS"]), count)) as pool:
        return pool.map(fn, jobs)
