"""Select the optional private MuJoCo/Pinocchio installation before native imports."""
import os
import sys
from pathlib import Path


def activate():
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    default = Path.home() / ".local/share/comla" / ("py" + version.replace(".", ""))
    packages = Path(os.environ.get("COMLA_PACKAGES", default)).expanduser()
    if packages.is_dir():
        prefix = packages / "cmeel.prefix/lib" / ("python" + version) / "site-packages"
        sys.path[:0] = [str(prefix), str(packages)]
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
