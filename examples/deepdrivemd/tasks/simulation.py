"""Simulation task (DeepDriveSim simulation.py kernel sequence).

Reads its parent's output when it has one, runs num_step matrix steps, writes its own output
and reads it back.
"""

import os

from common import base_parser, detect_device, gpu_index
from oplog import OpLog

import wfMiniAPI.kernel as wf


def main():
    p = base_parser("DeepDriveMD simulation", read_size=6_000_000)
    p.add_argument("--sim_id", type=int, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--parent_id", type=int, default=-1)
    p.add_argument("--mat_size", type=int, default=5000)
    p.add_argument("--num_step", type=int, default=100)
    a = p.parse_args()

    dev = detect_device(a.device)
    msz = a.mat_size
    os.makedirs(a.sim_dir, exist_ok=True)
    ops = OpLog(
        a.op_log,
        task="simulation",
        unit_id=a.sim_id,
        iteration=a.iteration,
        device=dev,
        gpu_index=gpu_index(dev),
    )

    if a.parent_id >= 0:
        with ops.op("sim.read_parent", "io"):
            wf.readNonMPI(a.read_size, a.sim_dir, a.parent_id)
    with ops.op("sim.init", "compute"):
        wf.generateRandomNumber(dev, msz)
        wf.generateRandomNumber(dev, msz)
    for _ in range(a.num_step):
        with ops.op("sim.step", "compute"):
            wf.axpy(dev, msz)
            wf.axpy(dev, msz)
            wf.generateRandomNumber(dev, msz * msz)
            wf.inplaceCompute(dev, msz * msz, 1, "square")
            wf.matMulGeneral(dev, [msz, msz], [msz], ([1], [0]))
    if dev == "gpu":
        with ops.op("sim.d2h", "transfer"):
            wf.dataCopyD2H(msz)
    with ops.op("sim.write", "io"):
        wf.writeNonMPI(a.write_size, a.sim_dir, a.sim_id)
    with ops.op("sim.read_own", "io"):
        wf.readNonMPI(a.read_size, a.sim_dir, a.sim_id)


if __name__ == "__main__":
    main()
