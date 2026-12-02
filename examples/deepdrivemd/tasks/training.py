"""Training task (DeepDriveSim training.py kernel sequence) on one iteration's outputs."""

import os

from common import base_parser, detect_device, gpu_index
from oplog import OpLog

import wfMiniAPI.kernel as wf


def main():
    p = base_parser("DeepDriveMD training")
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--sim_ids", required=True, help="comma-separated sim ids of this iteration")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--num_mult", type=int, default=10)
    p.add_argument("--num_sample", type=int, default=100)
    p.add_argument("--dense_dim_in", type=int, default=12544)
    p.add_argument("--dense_dim_out", type=int, default=128)
    a = p.parse_args()

    dev = detect_device(a.device)
    first = int(a.sim_ids.split(",")[0])
    ns, di, do = a.num_sample, a.dense_dim_in, a.dense_dim_out
    os.makedirs(a.model_dir, exist_ok=True)
    ops = OpLog(
        a.op_log,
        task="training",
        unit_id=a.iteration,
        iteration=a.iteration,
        device=dev,
        gpu_index=gpu_index(dev),
    )

    with ops.op("train.read", "io"):
        wf.readNonMPI(a.read_size, a.sim_dir, first)
    with ops.op("train.preprocess", "wait", expected_s=a.preprocess_time):
        wf.sleep(a.preprocess_time)
    with ops.op("train.load", "compute"):
        wf.generateRandomNumber(dev, ns * di)
        wf.generateRandomNumber(dev, di * do)
    if dev == "gpu":
        with ops.op("train.h2d", "transfer"):
            wf.dataCopyH2D(di * do)
    for epoch in range(a.num_epochs):
        if dev == "gpu":
            with ops.op("train.h2d", "transfer", epoch=epoch):
                wf.dataCopyH2D(ns * di)
        for _ in range(a.num_mult):
            with ops.op("train.matmul", "compute", epoch=epoch):
                wf.matMulGeneral(dev, [ns, di], [di, do], ([1], [0]))
            with ops.op("train.axpy", "compute", epoch=epoch):
                wf.axpy(dev, di * do)
    if dev == "gpu":
        with ops.op("train.d2h", "transfer"):
            wf.dataCopyD2H(di * do)
    with ops.op("train.write", "io"):
        wf.writeNonMPI(a.write_size, a.model_dir, a.iteration)


if __name__ == "__main__":
    main()
