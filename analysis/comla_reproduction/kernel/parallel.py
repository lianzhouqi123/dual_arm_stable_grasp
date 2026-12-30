"""Fork only after replay. Each perturbation needs an independent simulator state."""

import os
import traceback


def isolated(function, items, limit=4):
    pending = set()
    failed = False
    for item in items:
        if len(pending) >= limit:
            pid, status = os.wait()
            pending.remove(pid)
            failed |= status != 0
        if failed:
            break
        pid = os.fork()
        if pid == 0:
            try:
                function(item)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        pending.add(pid)
    for pid in pending:
        failed |= os.waitpid(pid, 0)[1] != 0
    if failed:
        raise RuntimeError(f"{function.__name__} failed in child process")
