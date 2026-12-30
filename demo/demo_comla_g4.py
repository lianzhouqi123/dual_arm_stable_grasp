"""CoMLA G4 rigid grasp, 8.5–25 s, standalone scene generation."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo._shared.comla_environment import activate

if __name__ == "__main__":
    activate()
import mujoco
import numpy as np
from dataclasses import replace
from developsuit.ch5_4_generalization.configuration import (
    CASES,
    GRASP_ANGLES_DEG,
    standalone_controller_config,
    write,
    read,
)
from developsuit.ch5_4_generalization.run import load_runtime, _live_viewer
from developsuit.ch5_4_generalization.disturbance import generate
from developsuit.controllers.comla_p0 import P0Feedback, BASE_STD, ORIGINAL_STD
from developsuit.runtime import local_fullband_plant as plant
from developsuit.runtime.comla_observer import MultiArmObserver
from developsuit.utils.comla_wrenches import weld_measurement
from developsuit.utils.plot_array_recorder import PlotArrayRecorder


def setup(out, scheme):
    from developsuit.ch5_4_generalization.grasp_scene import build_standalone_case

    scene = out / "inputs" / CASES["G4"][0]
    scene.mkdir(parents=True)
    write(out / "inputs/FROZEN_CONFIG.json", standalone_controller_config())
    build_standalone_case(scene, n=4, angles_deg=GRASP_ANGLES_DEG["G4"])
    rt, _, _ = load_runtime(out, "G4")
    conf = read(ROOT / "configs/comla_p0_primary.json")
    for attr, key in [("v3", "NTSMC"), ("config", "primary_config")]:
        params = {
            k: np.array(v) if isinstance(v, list) else v for k, v in conf[key].items()
        }
        setattr(rt.controller, attr, replace(getattr(rt.controller, attr), **params))
    rt.observer = rt.acquisition = MultiArmObserver(rt)
    rt.comla_causal = True
    if scheme == "P0":
        rt.p0_feedback = P0Feedback(rt.calibration["grasps"])
    return rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=["P0", "B3-C"], default="P0")
    parser.add_argument("--disturbance-scale", type=float, default=1.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/comla_g4" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.disturbance_scale) or args.disturbance_scale < 0:
        parser.error("扰动倍率须为非负有限值")
    if mujoco.__version__ != "3.11.0":
        parser.error("需要 MuJoCo 3.11.0")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rt = setup(out, args.controller)
    addr = rt.model.joint("transport_object_freejoint").qposadr[0]
    task = plant._build_task_schedule(rt.data.qpos[addr : addr + 7].copy(), "circle")
    mount = np.zeros((25000, 4, 6))
    mount[17000:] = generate(4, count=8000, start_s=17.0)["injected"] * (
        args.disturbance_scale * BASE_STD / ORIGINAL_STD
    )
    write(
        out / "run_parameters.json",
        dict(controller=args.controller, scale=args.disturbance_scale, seed=20261025),
    )
    writer = PlotArrayRecorder(out, 16500)
    with _live_viewer(rt.model, rt.data, args.viewer) as viewer:
        for i in range(8500, 25000):
            q = rt.data.qpos.copy()
            row = rt.compute(
                *(
                    task[k][i]
                    for k in ("desired_pose", "desired_twist", "desired_acceleration")
                ),
                i * 0.001
            )
            rt.apply(row, mount[i])
            weld = weld_measurement(rt.model, rt.data, [e["equality"] for e in rt.entries])
            writer.append(
                dict(
                    q=q,
                    **weld,
                    mount=mount[i],
                    **{
                        k: v
                        for k, v in row.items()
                        if k.startswith("p0_")
                        or k
                        in (
                            "time",
                            "torque_requested",
                            "contacts_feedback",
                            "desired_contact",
                            "desired_payload_pose",
                            "RBF_torque",
                            "primary_packet_age",
                        )
                    }
                )
            )
            if viewer and i % 20 == 0:
                viewer.sync()
            if (i + 1) % 1000 == 0:
                print(args.controller, "G4", (i + 1) / 1000, "s", flush=True)
    writer.combine()
    print(out)


if __name__ == "__main__":
    main()
