"""Shared helpers for the task scripts."""

import argparse


def detect_device(requested: str = "auto") -> str:
    """'cpu' when asked for it. Otherwise 'gpu' when CuPy is installed and a GPU is present;
    'cpu' when there is no CuPy or no GPU. A GPU that is present but cannot run a kernel (for
    example a missing CUDA library) raises here: it is not silently replaced by the CPU."""
    if requested == "cpu":
        return "cpu"
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() == 0:
            return "cpu"
    except Exception:
        return "cpu"
    cupy.dot(cupy.ones(2), cupy.ones(2))  # a GPU kernel: raises if the GPU cannot run it
    cupy.cuda.Stream.null.synchronize()
    return "gpu"


def gpu_index(dev: str) -> int:
    """The index of the GPU this process uses, as CuPy numbers the visible devices; -1 on CPU."""
    if dev != "gpu":
        return -1
    import cupy

    return int(cupy.cuda.runtime.getDevice())


def base_parser(description: str, read_size: int = 0) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--sim_dir", required=True)
    p.add_argument("--op_log", default="")
    p.add_argument("--read_size", type=int, default=read_size)
    p.add_argument("--write_size", type=int, default=3_500_000)
    p.add_argument("--preprocess_time", type=float, default=0.0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p
