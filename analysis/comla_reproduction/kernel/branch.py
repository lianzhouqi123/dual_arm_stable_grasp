import os, sys, hashlib, json
from pathlib import Path
import numpy as np

P = Path(os.environ["P"])
C = Path(os.environ["H3"])


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def js(path):
    return json.loads(path.read_text())


def mx(v):
    return float(np.max(abs(v)))
