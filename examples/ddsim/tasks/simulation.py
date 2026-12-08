#!/usr/bin/env python

import argparse
import os
import socket
import time

import wfMiniAPI.kernel as wf


def parse_args():
    parser = argparse.ArgumentParser(description="DDSim mini-app: simulation")
    parser.add_argument(
        "--phase",
        type=int,
        default=0,
        help="the current phase of workflow, all phases do the same thing except rng",
    )
    parser.add_argument(
        "--mat_size",
        type=int,
        default=5000,
        help="the matrix with have size of mat_size * mat_size",
    )
    parser.add_argument(
        "--data_root_dir", default="./", help="the root dir of gsas output data"
    )
    parser.add_argument(
        "--num_step",
        type=int,
        default=100000,
        help="number of matrix mult to perform, need to be larger than num_worker!",
    )
    parser.add_argument(
        "--write_size",
        type=int,
        default=3500000,
        help="size of bytes written to disk, -1 means write data to disk once",
    )
    parser.add_argument(
        "--read_size", type=int, default=6000000, help="size of bytes read from disk"
    )
    parser.add_argument(
        "--instance_index",
        type=int,
        required=True,
        help="use to distinguish different sim task. Should be from 0~n-1",
    )
    args = parser.parse_args()

    return args


def main():

    print(
        f"Temp for Darshan, sim, PID = {os.getpid()}, hostname = {socket.gethostname()}"
    )
    start_time = time.time()

    args = parse_args()
    print(args)

    root_path = args.data_root_dir + f"/phase{args.phase}" + "/"
    print("root_path for data = ", root_path)
    os.makedirs(root_path, exist_ok=True)

    msz = args.mat_size

    try:
        import cupy

        cupy.cuda.runtime.getDevice()  # raises if no GPU / driver mismatch
        device = "gpu"
    except Exception:
        device = "cpu"

    print("device is ", device)
    wf.generateRandomNumber(device, msz)
    wf.generateRandomNumber(device, msz)

    num_step = args.num_step
    checkpoint_step = max(1, num_step // 10)

    print(f"Running time of step 1 is {time.time() - start_time} seconds")

    # Phase 1: run to an early checkpoint (10% of the steps), so training and
    # prediction have this sim's data while it is still running.
    for _ in range(checkpoint_step):
        wf.axpy(device, msz)
        wf.axpy(device, msz)
        wf.generateRandomNumber(device, msz * msz)
        wf.inplaceCompute(device, msz * msz, 1, "square")
        wf.matMulGeneral(device, [msz, msz], [msz], ([1], [0]))

    if device == "gpu":
        wf.dataCopyD2H(msz)
    # The checkpoint goes to its own directory, so readers never see a
    # half-written final output in phase<N>/.
    ckpt_path = root_path + "ckpt/"
    os.makedirs(ckpt_path, exist_ok=True)
    wf.writeNonMPI(args.write_size, ckpt_path, args.instance_index)
    elapsed = time.time() - start_time
    print(
        f"Early checkpoint written at step {checkpoint_step}/{num_step}: {elapsed:.1f}s"
    )

    # Phase 2: continue main computation (prediction/cancel may fire during this phase)
    for _ in range(num_step - checkpoint_step):
        wf.axpy(device, msz)
        wf.axpy(device, msz)
        wf.generateRandomNumber(device, msz * msz)
        wf.inplaceCompute(device, msz * msz, 1, "square")
        wf.matMulGeneral(device, [msz, msz], [msz], ([1], [0]))
    print(f"Running time of step 2 is {time.time() - start_time} seconds")

    if device == "gpu":
        wf.dataCopyD2H(msz)

    print(f"Running time of step 3 is {time.time() - start_time} seconds")

    wf.writeNonMPI(args.write_size, root_path, args.instance_index)
    wf.readNonMPI(args.read_size, root_path, args.instance_index)
    end_time = time.time()
    print(f"Total simulation time is {end_time - start_time} seconds")


if __name__ == "__main__":
    main()
