from branch import *
import time, inspect, textwrap
import mujoco as mj
from developsuit.ch5_4_generalization.run import load_runtime, CASES
from gain import Feedback

H = H6 = C
R6 = Path(os.environ["R6"])
scene = R6 / "scene"


def folder(c):
    return scene / "inputs" / CASES[c][0]


def schedule(c):
    return np.load(folder(c) / "TASK_SCHEDULE.npz")


def path6(c, g, b):
    return R6 / (c + "_" + g + "_" + b)


def tr(x):
    return x.swapaxes(-2, -1)


def mv(A, x):
    return (A @ x[..., None])[..., 0]
