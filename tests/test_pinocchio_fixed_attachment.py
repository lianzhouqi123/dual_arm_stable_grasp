from pathlib import Path
import unittest

import mujoco
import numpy as np

from developsuit.utils.pinocchio_dynamics import PinocchioArmDynamics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
XML_PATH = (
    PROJECT_ROOT
    / "developsuit/assets/robots/lunar_terrain/mobile_robot_lunar_terrain.xml"
)


class PinocchioFixedAttachmentTest(unittest.TestCase):
    def test_gripper_inertias_are_rigidly_merged_into_arm_mass_matrix(self):
        model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        data = mujoco.MjData(model)
        q = np.array([0.2, -0.7, -1.8, 0.3, 1.1, -0.4], dtype=np.float64)

        for suffix in ("", "_2"):
            with self.subTest(robot_suffix=suffix):
                joint_names = tuple(f"joint{i}_left{suffix}" for i in range(1, 7))
                arm_root = f"arm_base_link_left{suffix}"
                gripper_root = f"base_gripper_left{suffix}"
                arm_only = PinocchioArmDynamics(XML_PATH, arm_root, joint_names)
                with_gripper = PinocchioArmDynamics(
                    XML_PATH,
                    arm_root,
                    joint_names,
                    fixed_body_subtrees=(gripper_root,),
                )

                joint_ids = np.array(
                    [
                        mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                        )
                        for joint_name in joint_names
                    ],
                    dtype=np.int32,
                )
                qpos_adrs = model.jnt_qposadr[joint_ids]
                dof_adrs = model.jnt_dofadr[joint_ids]
                data.qpos[qpos_adrs] = q
                mujoco.mj_forward(model, data)
                full_mass = np.zeros((model.nv, model.nv), dtype=np.float64)
                mujoco.mj_fullM(model, full_mass, data.qM)
                mujoco_arm_mass = full_mass[np.ix_(dof_adrs, dof_adrs)]

                self.assertAlmostEqual(
                    with_gripper.total_mass - arm_only.total_mass,
                    0.983465941,
                    places=9,
                )
                np.testing.assert_allclose(
                    with_gripper.mass_matrix(q),
                    mujoco_arm_mass,
                    rtol=1e-10,
                    atol=1e-12,
                )
                self.assertGreater(
                    with_gripper.mass_matrix(q)[5, 5],
                    30.0 * arm_only.mass_matrix(q)[5, 5],
                )


if __name__ == "__main__":
    unittest.main()
