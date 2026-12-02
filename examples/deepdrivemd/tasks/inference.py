"""Inference task (DeepDriveSim agent.py kernel sequence): scores each sim of an iteration."""

import os
import random

import yaml
from common import base_parser, detect_device, gpu_index
from oplog import OpLog

import wfMiniAPI.kernel as wf


def main():
    p = base_parser("DeepDriveMD inference")
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--sim_ids", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--output_file", required=True)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--num_mult", type=int, default=1)
    p.add_argument("--num_mult_outlier", type=int, default=1)
    p.add_argument("--num_sample", type=int, default=100)
    p.add_argument("--dense_dim_in", type=int, default=12544)
    p.add_argument("--dense_dim_out", type=int, default=128)
    a = p.parse_args()

    dev = detect_device(a.device)
    ns, di, do = a.num_sample, a.dense_dim_in, a.dense_dim_out
    ids = [int(s) for s in a.sim_ids.split(",")]
    os.makedirs(a.model_dir, exist_ok=True)
    ops = OpLog(
        a.op_log,
        task="inference",
        unit_id=a.iteration,
        iteration=a.iteration,
        device=dev,
        gpu_index=gpu_index(dev),
    )

    with ops.op("inference.preprocess", "wait", expected_s=a.preprocess_time):
        wf.sleep(a.preprocess_time)
    with ops.op("inference.read", "io"):
        wf.readNonMPI(a.read_size, a.sim_dir, ids[0])
    with ops.op("inference.load", "compute"):
        wf.generateRandomNumber(dev, ns * di)
        wf.generateRandomNumber(dev, di * do)
    if dev == "gpu":
        with ops.op("inference.h2d", "transfer"):
            wf.dataCopyH2D(di * do)
            wf.dataCopyH2D(ns * di)
    for _ in range(a.num_mult):
        with ops.op("inference.matmul", "compute"):
            wf.matMulGeneral(dev, [ns, di], [di, do], ([1], [0]))
        with ops.op("inference.axpy", "compute"):
            wf.axpy(dev, di * do)
    for epoch in range(a.num_epochs):
        if dev == "gpu":
            with ops.op("inference.h2d", "transfer", epoch=epoch):
                wf.dataCopyH2D(ns * di)
        for _ in range(a.num_mult_outlier):
            with ops.op("inference.matmul", "compute", epoch=epoch):
                wf.matMulGeneral(dev, [ns, di], [di, ns], ([1], [0]))
            with ops.op("inference.axpy", "compute", epoch=epoch):
                wf.axpy(dev, di * do)
    with ops.op("inference.write", "io"):
        wf.writeNonMPI(a.write_size, a.model_dir, a.iteration)

    # Stand-in score per sim; a real model would use the trained model here.
    scores = {sid: random.random() for sid in ids}
    with open(a.output_file, "w") as f:
        yaml.dump(scores, f, sort_keys=True)


if __name__ == "__main__":
    main()
