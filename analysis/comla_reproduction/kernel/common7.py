from branch import *


def tr(x):
    return x.swapaxes(-2, -1)


def path7(g, t):
    return Path(os.environ["R7"]) / g / (t if t.startswith("G") else "V23_" + t)


def q7(c):
    a = np.array(
        [[1, -1, 1, -1], [1, 0, -1, 0], [0, 1, 0, -1]] if c == "G4" else [[1, -1]],
        float,
    )
    return (a / np.linalg.norm(a, axis=1)[:, None]).T


def skew(r):
    return np.cross(np.eye(3), r[..., None, :])


def average(x):
    return np.mean(x, 1, keepdims=True)


def system(x, r):
    f = x[:, :, :3]
    m = x[:, :, 3:]
    n = f.shape[1]
    R = skew(r)
    U = n * np.eye(3) + (R @ tr(R)).sum(1)
    C = (m + np.cross(r, f)).sum(1)
    u = np.linalg.solve(U, C[..., None])[..., 0]
    return np.concatenate(
        [f - average(f) + np.cross(r, u[:, None]), m - u[:, None]], 2
    ), np.concatenate([f.sum(1), C], 1)


# Original H1 snapshot indices, including aligned torque, force and mount peaks.
windows = {
    "11": [0, 10, 100, 490, 3000, 8490, 8500, 8510, 9000, 12000, 14420, 15510, 16490],
    "00": [8500],
    "D111": [8500, 12000, 15510],
    "D211": [8500, 12000, 15510],
    "G4_11": [8500, 12000, 14620],
}


def signals(tag):
    base = path7("P0", tag)
    names = ("j", "mu") if tag.startswith("G") else ("after", "preInput")
    return [np.load(base / (key + ".npy"), "r") for key in names]


def qualify(tag, rr):
    source = path7("P0", tag)
    dest = rr / "replay" / source.name
    for item in source.glob("*.npy"):
        if not np.array_equal(np.load(item, "r"), np.load(dest / item.name, "r")):
            raise ValueError(f"Replay mismatch: {tag}/{item.name}")
    if not tag.startswith("G"):
        for key in (
            "closed_loop",
            "pregrasp_timeseries",
            "initial_closed_chain_state",
            "step_ledger",
        ):
            rel = f"raw/B3/{key}.npz"
            with np.load(source / rel) as a, np.load(dest / rel) as b:
                for name in a.files:
                    if not np.array_equal(a[name], b[name]):
                        raise ValueError(f"Replay mismatch: {tag}/{key}/{name}")
    (rr / (tag + ".ok")).touch()
