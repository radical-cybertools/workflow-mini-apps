#!/usr/bin/env python

import argparse
import os
import socket
import time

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
    parser = argparse.ArgumentParser(description="DDSim mini-app: training")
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
        "--model_dir",
        default="",
        help="directory to write model output; defaults to data_root_dir",
    )
    parser.add_argument(
        "--num_sample", type=int, default=100, help="num of samples in matrix mult"
    )
    parser.add_argument(
        "--num_mult", type=int, default=10, help="number of matrix mult to perform"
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
        help="the matrix size is mat_size * mat_size, the same as it is in simulation",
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
        help="use to distinguish different training task. Should be from 0~n-1",
    )
    parser.add_argument(
        "--sim_index",
        type=int,
        default=None,
        help="the simulation whose early checkpoint to read (default: instance_index)",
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

    # Train on a sim's early checkpoint (phase<N>/ckpt/): the manager passes a
    # sim that has completed (--sim_index), so the checkpoint exists; a sim writes
    # its final output to phase<N>/ only when it ends.
    sim_index = args.instance_index if args.sim_index is None else args.sim_index
    wf.readNonMPI(args.read_size, root_path + "ckpt/", sim_index)
    wf.sleep(args.preprocess_time)
    wf.generateRandomNumber(device, args.num_sample * args.dense_dim_in)
    wf.generateRandomNumber(device, args.dense_dim_in * args.dense_dim_out)
    if device == "gpu":
        wf.dataCopyH2D(args.dense_dim_in * args.dense_dim_out)

    for _ in range(args.num_epochs):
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

    if device == "gpu":
        wf.dataCopyD2H(args.dense_dim_in * args.dense_dim_out)
    wf.writeNonMPI(args.write_size, model_path, args.instance_index)

    end_time = time.time()
    print(f"Total training time is {end_time - start_time} seconds")


if __name__ == "__main__":
    main()
