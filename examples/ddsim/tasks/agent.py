#!/usr/bin/env python

import argparse
import os
import random
import socket
import time

import yaml

import wfMiniAPI.kernel as wf


def pick_device():
    """gpu when CuPy is installed and sees a GPU, else cpu."""
    try:
        import cupy

        cupy.cuda.runtime.getDevice()  # raises if no GPU / driver mismatch
        return "gpu"
    except Exception:
        return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="DDSim mini-app: prediction (agent)")
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=300,
        metavar="N",
        help="number of epochs to train (default: 300)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="cpu, gpu, or auto: gpu when CuPy finds one (default: auto)",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=0,
        help="the current phase of workflow, phase0 will not read model",
    )
    parser.add_argument(
        "--data_root_dir", default="./", help="the root dir of gsas output data"
    )
    parser.add_argument(
        "--output_file",
        default="predictions.yaml",
        help="the prediction scores (YAML: sim index -> score)",
    )
    parser.add_argument(
        "--num_sample", type=int, default=100, help="num of samples in matrix mult"
    )
    parser.add_argument(
        "--num_mult", type=int, default=10, help="number of matrix mult to perform"
    )
    parser.add_argument(
        "--num_mult_outlier",
        type=int,
        default=10,
        help="number of matrix mult per epoch on the outlier batch",
    )
    parser.add_argument(
        "--dense_dim_in",
        type=int,
        default=12544,
        help="dim for most heavy dense layer, input",
    )
    parser.add_argument(
        "--dense_dim_out",
        type=int,
        default=128,
        help="dim for most heavy dense layer, output",
    )
    parser.add_argument(
        "--mat_size",
        type=int,
        default=5000,
        help="the matrix with have size of mat_size * mat_size",
    )
    parser.add_argument(
        "--preprocess_time", type=float, default=20.0, help="time for doing preprocess"
    )
    parser.add_argument(
        "--read_size", type=int, default=0, help="size of bytes read from disk"
    )
    parser.add_argument(
        "--write_size",
        type=int,
        default=3500000,
        help="size of bytes written to disk, -1 means write data to disk once",
    )
    parser.add_argument(
        "--instance_index",
        type=int,
        required=True,
        help="use to distinguish different agent task. Should be from 0~n-1",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        default=0,
        help="workflow iteration; combined with sim_tag to seed emulated predictions",
    )
    parser.add_argument(
        "--model_dir",
        default="",
        help="directory to write model output; defaults to data_root_dir",
    )
    parser.add_argument(
        "--train_dir",
        default="",
        help="directory training wrote the model to, read before inference; "
        "defaults to data_root_dir",
    )

    args = parser.parse_args()

    return args


def main():

    print(
        f"Temp for Darshan, ml, PID = {os.getpid()}, hostname = {socket.gethostname()}"
    )
    start_time = time.time()

    args = parse_args()
    print(args)

    root_path = args.data_root_dir + f"/phase{args.phase}" + "/"
    model_path = (args.model_dir or args.data_root_dir) + f"/phase{args.phase}" + "/"
    os.makedirs(model_path, exist_ok=True)
    print("root_path for data = ", root_path)
    print("model_path for output = ", model_path)

    device = args.device if args.device != "auto" else pick_device()

    wf.sleep(args.preprocess_time)
    # load the model this iteration's training wrote (it always exists: training
    # runs first); not a simulation's output, which a killed sim never writes
    train_path = (args.train_dir or args.data_root_dir) + f"/phase{args.phase}" + "/"
    wf.readNonMPI(args.read_size, train_path, args.instance_index)
    wf.generateRandomNumber(device, args.num_sample * args.dense_dim_in)
    wf.generateRandomNumber(device, args.dense_dim_in * args.dense_dim_out)
    if device == "gpu":
        wf.dataCopyH2D(args.dense_dim_in * args.dense_dim_out)

    if device == "gpu":
        wf.dataCopyH2D(args.num_sample * args.dense_dim_in)
    for _ in range(args.num_mult):
        wf.matMulGeneral(
            device,
            [args.num_sample, args.dense_dim_in],
            [args.dense_dim_in, args.dense_dim_out],
            ([1], [0]),
        )
        wf.axpy(device, args.dense_dim_in * args.dense_dim_out)

    for _ in range(args.num_epochs):
        if device == "gpu":
            wf.dataCopyH2D(args.num_sample * args.dense_dim_in)
        for _ in range(args.num_mult_outlier):
            wf.matMulGeneral(
                device,
                [args.num_sample, args.dense_dim_in],
                [args.dense_dim_in, args.num_sample],
                ([1], [0]),
            )
            wf.axpy(device, args.dense_dim_in * args.dense_dim_out)

    wf.writeNonMPI(args.write_size, model_path, args.instance_index)

    # Emulated policy: score is a deterministic function of (sim_tag, iteration)
    # so stop_simulation() makes reproducible decisions across runs.
    # A real workflow would replace this with model inference output.
    # Score every sim with data: finished ones (phase<N>/) and running ones,
    # whose early checkpoint is in phase<N>/ckpt/.  Only data_<rank>_<sim>.h5
    # files count; the ckpt directory itself is not a sim.
    results = {}
    for d in (root_path, os.path.join(root_path, "ckpt")):
        if not os.path.isdir(d):
            continue
        for filename in os.listdir(d):
            if not (filename.startswith("data_") and filename.endswith(".h5")):
                continue
            sim_tag = int(filename[: -len(".h5")].split("_")[-1])
            # A str seed: a tuple raises TypeError on Python 3.11+.
            rng = random.Random(f"{sim_tag}:{args.iteration}")
            results[sim_tag] = rng.random()

    with open(args.output_file, "w") as f:
        yaml.dump(results, f, sort_keys=True)
    end_time = time.time()
    print(f"Total running time is {end_time - start_time} seconds")


if __name__ == "__main__":
    main()
