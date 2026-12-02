"""Selection task: picks the num_select highest-scoring sims of an iteration as next starts."""

import os

import yaml
from common import base_parser, gpu_index
from oplog import OpLog

import wfMiniAPI.kernel as wf


def main():
    p = base_parser("DeepDriveMD selection")
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--scores_file", required=True)
    p.add_argument("--num_select", type=int, required=True)
    p.add_argument("--selected_file", required=True)
    p.add_argument("--sel_dir", required=True)
    a = p.parse_args()

    dev = "cpu"
    os.makedirs(a.sel_dir, exist_ok=True)
    ops = OpLog(
        a.op_log,
        task="selection",
        unit_id=a.iteration,
        iteration=a.iteration,
        device=dev,
        gpu_index=gpu_index(dev),
    )

    with open(a.scores_file) as f:
        scores = yaml.safe_load(f)
    with ops.op("select.read", "io"):
        wf.readNonMPI(a.read_size, a.sim_dir, next(iter(scores)))
    chosen = sorted(scores, key=scores.get, reverse=True)[: a.num_select]
    with ops.op("select.write", "io"):
        wf.writeNonMPI(a.write_size, a.sel_dir, a.iteration)
    with open(a.selected_file, "w") as f:
        yaml.dump(chosen, f)


if __name__ == "__main__":
    main()
