"""Per-operation timing log (EO1). One JSON line per operation; no-op when path is empty."""

import contextlib
import json
import os
import socket
import time


class OpLog:
    def __init__(self, path, **meta):
        self.path = path
        self.meta = meta

    @contextlib.contextmanager
    def op(self, name, kind, **attrs):
        t0 = time.time()
        try:
            yield
        finally:
            if self.path:
                rec = {
                    "op": name,
                    "kind": kind,
                    "t0": t0,
                    "duration_s": time.time() - t0,
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    **self.meta,
                    **attrs,
                }
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
