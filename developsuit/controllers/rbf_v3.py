"""Independent RBF-V3 common and local-arm adaptive robust controllers.

All V3 and RBF controller equations are implemented in this module.  It does
not import any other developsuit controller or demo module.  Only shared
kinematics/dynamics utilities are imported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from developsuit.utils.pinocchio_dynamics import PinocchioArmDynamics
from developsuit.utils.transform_utils import (
    mat2quat, normalize_quat_wxyz, quat2axisangle, quat2mat,
    quat_inverse, quat_multiply,
)



# Payload/grasp estimate and common EEF geometry
SQRT2 = float(np.sqrt(2.0))


def _array(value: Sequence[float], shape: tuple[int, ...], name: str, *, immutable: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).reshape(shape).copy()
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    if immutable:
        result.setflags(write=False)
    return result


def _pose_error(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
    qerr = normalize_quat_wxyz(quat_multiply(target[3:], quat_inverse(actual[3:])))
    if qerr[0] < 0.0:
        qerr = -qerr
    return np.r_[target[:3] - actual[:3], quat2axisangle(qerr)]


def _compose_pose(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.r_[
        first[:3] + quat2mat(first[3:]) @ second[:3],
        normalize_quat_wxyz(quat_multiply(first[3:], second[3:])),
    ]


def _inverse_pose(pose: np.ndarray) -> np.ndarray:
    rotation_t = quat2mat(pose[3:]).T
    return np.r_[-rotation_t @ pose[:3], normalize_quat_wxyz(quat_inverse(pose[3:]))]


def grasp_blocks_from_points(payload_com_world: Sequence[float], contact_positions_world: Sequence[Sequence[float]]) -> np.ndarray:
    """Build the two physical wrench maps using estimator-owned geometry."""
    com = _array(payload_com_world, (3,), "payload_com_world")
    contacts = _array(contact_positions_world, (2, 3), "contact_positions_world")
    blocks = np.zeros((2, 6, 6), dtype=np.float64)
    for arm, position in enumerate(contacts):
        x, y, z = position - com
        blocks[arm, :3, :3] = np.eye(3)
        blocks[arm, 3:, :3] = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        blocks[arm, 3:, 3:] = np.eye(3)
    return blocks


def minimum_norm_static_contacts(grasp_blocks: np.ndarray, payload_mass_kg: float, gravity_magnitude: float = 9.81) -> np.ndarray:
    blocks = _array(grasp_blocks, (2, 6, 6), "grasp_blocks")
    mass = float(payload_mass_kg)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("payload_mass_kg must be finite and positive")
    desired = np.array([0.0, 0.0, mass * abs(float(gravity_magnitude)), 0.0, 0.0, 0.0])
    return (np.linalg.pinv(np.hstack(blocks), rcond=1.0e-12) @ desired).reshape(2, 6)


@dataclass(frozen=True)
class PayloadGraspEstimate:
    """Formal payload/grasp estimator output consumed by the controller."""

    payload_mass_est: float
    payload_COM_est: np.ndarray
    grasp_transform_arm1_est: np.ndarray
    grasp_transform_arm2_est: np.ndarray
    G_est: np.ndarray
    grasp_blocks_est: np.ndarray
    object_pose_est: np.ndarray
    object_twist_est: np.ndarray
    timestamp: float
    validity: bool

    def __post_init__(self):
        if not np.isfinite(self.payload_mass_est) or self.payload_mass_est <= 0.0:
            raise ValueError("payload_mass_est must be finite and positive")
        if not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        for name, shape in (
            ("payload_COM_est", (3,)),
            ("grasp_transform_arm1_est", (7,)),
            ("grasp_transform_arm2_est", (7,)),
            ("G_est", (6, 12)),
            ("grasp_blocks_est", (2, 6, 6)),
            ("object_pose_est", (7,)),
            ("object_twist_est", (6,)),
        ):
            object.__setattr__(self, name, _array(getattr(self, name), shape, name, immutable=True))

    @property
    def grasp_transforms(self) -> np.ndarray:
        result = np.vstack((self.grasp_transform_arm1_est, self.grasp_transform_arm2_est))
        result.setflags(write=False)
        return result


class NominalPayloadGraspEstimator:
    """Wiring-qualified estimator using explicit nominal priors.

    Payload mass, reference-to-COM, and grasp transforms are configured priors.
    Object pose/twist are estimated online from the two measured EEF states.
    """

    def __init__(self, payload_mass_kg: float, com_from_reference_object: Sequence[float], grasp_transforms_object: Sequence[Sequence[float]]):
        self.payload_mass = float(payload_mass_kg)
        self.com_prior = _array(com_from_reference_object, (3,), "com_from_reference_object", immutable=True)
        self.grasps = _array(grasp_transforms_object, (2, 7), "grasp_transforms_object", immutable=True)

    @staticmethod
    def _mean_pose(poses: np.ndarray) -> np.ndarray:
        position = np.mean(poses[:, :3], axis=0)
        quaternions = poses[:, 3:].copy()
        for index in range(1, len(quaternions)):
            if np.dot(quaternions[0], quaternions[index]) < 0.0:
                quaternions[index] *= -1.0
        quaternion = normalize_quat_wxyz(np.mean(quaternions, axis=0))
        return np.r_[position, quaternion]

    def estimate(self, eef_poses_world: Sequence[Sequence[float]], eef_twists_world: Sequence[Sequence[float]], timestamp: float) -> PayloadGraspEstimate:
        eef_poses = _array(eef_poses_world, (2, 7), "eef_poses_world")
        eef_twists = _array(eef_twists_world, (2, 6), "eef_twists_world")
        object_candidates = np.asarray([_compose_pose(eef_poses[k], _inverse_pose(self.grasps[k])) for k in range(2)])
        object_pose = self._mean_pose(object_candidates)
        object_twist = np.mean(eef_twists, axis=0)
        rotation = quat2mat(object_pose[3:])
        com_world = object_pose[:3] + rotation @ self.com_prior
        contacts_world = np.asarray([object_pose[:3] + rotation @ grasp[:3] for grasp in self.grasps])
        blocks = grasp_blocks_from_points(com_world, contacts_world)
        return PayloadGraspEstimate(
            payload_mass_est=self.payload_mass,
            payload_COM_est=com_world,
            grasp_transform_arm1_est=self.grasps[0],
            grasp_transform_arm2_est=self.grasps[1],
            G_est=np.hstack(blocks),
            grasp_blocks_est=blocks,
            object_pose_est=object_pose,
            object_twist_est=object_twist,
            timestamp=float(timestamp),
            validity=bool(np.all(np.isfinite(object_candidates))),
        )


@dataclass(frozen=True)
class CommonPDConfig:
    kp_common: np.ndarray
    kd_common: np.ndarray
    gravity_magnitude: float = 9.81

    def __post_init__(self):
        object.__setattr__(self, "kp_common", _array(self.kp_common, (6,), "kp_common", immutable=True))
        object.__setattr__(self, "kd_common", _array(self.kd_common, (6,), "kd_common", immutable=True))
        if not np.isfinite(self.gravity_magnitude) or self.gravity_magnitude <= 0.0:
            raise ValueError("gravity_magnitude must be finite and positive")


class DeployableCommonPD:
    """Frozen common-only law with zero relative command and raw execution."""

    def __init__(self, config: CommonPDConfig):
        self.config = config

    @staticmethod
    def desired_eef_poses(desired_object_pose: np.ndarray, grasp_transforms: np.ndarray) -> np.ndarray:
        return np.asarray([_compose_pose(desired_object_pose, grasp) for grasp in grasp_transforms])

    @staticmethod
    def desired_common_twist(desired_object_pose: np.ndarray, desired_object_twist: np.ndarray, grasp_transforms: np.ndarray) -> np.ndarray:
        rotation = quat2mat(desired_object_pose[3:])
        values = []
        for grasp in grasp_transforms:
            radius = rotation @ grasp[:3]
            values.append(np.r_[desired_object_twist[:3] + np.cross(desired_object_twist[3:], radius), desired_object_twist[3:]])
        return (values[0] + values[1]) / SQRT2

    def common_terms(self, desired_object_pose: Sequence[float], desired_object_twist: Sequence[float], eef_poses_world: Sequence[Sequence[float]], eef_twists_world: Sequence[Sequence[float]], grasp_transforms: Sequence[Sequence[float]]) -> dict[str, np.ndarray]:
        desired_pose = _array(desired_object_pose, (7,), "desired_object_pose")
        desired_twist = _array(desired_object_twist, (6,), "desired_object_twist")
        poses = _array(eef_poses_world, (2, 7), "eef_poses_world")
        twists = _array(eef_twists_world, (2, 6), "eef_twists_world")
        grasps = _array(grasp_transforms, (2, 7), "grasp_transforms")
        desired_eef = self.desired_eef_poses(desired_pose, grasps)
        errors = np.asarray([_pose_error(desired_eef[k], poses[k]) for k in range(2)])
        common_error = (errors[0] + errors[1]) / SQRT2
        relative_error = (errors[0] - errors[1]) / SQRT2
        common_twist = (twists[0] + twists[1]) / SQRT2
        relative_twist = (twists[0] - twists[1]) / SQRT2
        desired_common = self.desired_common_twist(desired_pose, desired_twist, grasps)
        u_p = self.config.kp_common * common_error
        u_d = -self.config.kd_common * (common_twist - desired_common)
        return {
            "common_error": common_error,
            "relative_error": relative_error,
            "common_twist_error": common_twist - desired_common,
            "relative_twist_error": relative_twist,
            "u_P": u_p,
            "u_D": u_d,
            "u_C": u_p + u_d,
            "u_R": np.zeros(6),
        }

    def centralized(self, *, desired_object_pose: Sequence[float], desired_object_twist: Sequence[float], eef_poses_world: Sequence[Sequence[float]], eef_twists_world: Sequence[Sequence[float]], grasp_transforms: Sequence[Sequence[float]], grasp_blocks: np.ndarray, payload_mass_kg: float, jacobians: np.ndarray, arm_bias_nominal: Sequence[float]) -> dict[str, np.ndarray]:
        terms = self.common_terms(desired_object_pose, desired_object_twist, eef_poses_world, eef_twists_world, grasp_transforms)
        jac = _array(jacobians, (2, 6, 6), "jacobians")
        bias = _array(arm_bias_nominal, (12,), "arm_bias_nominal")
        static_contacts = minimum_norm_static_contacts(grasp_blocks, payload_mass_kg, self.config.gravity_magnitude)
        feedback_contacts = np.vstack((terms["u_C"] / SQRT2, terms["u_C"] / SQRT2))
        tau_static = np.concatenate([jac[k].T @ static_contacts[k] for k in range(2)])
        tau_feedback = np.concatenate([jac[k].T @ feedback_contacts[k] for k in range(2)])
        return {**terms, "static_contacts": static_contacts, "tau_static": tau_static, "tau_feedback": tau_feedback, "tau_nominal": bias + tau_static + tau_feedback}

    def local(self, *, arm: int, desired_object_pose: Sequence[float], desired_object_twist: Sequence[float], paired_eef_poses_world: Sequence[Sequence[float]], paired_eef_twists_world: Sequence[Sequence[float]], estimate: PayloadGraspEstimate, own_jacobian: np.ndarray, own_bias_nominal: Sequence[float]) -> dict[str, np.ndarray]:
        if arm not in (0, 1):
            raise ValueError("arm must be 0 or 1")
        terms = self.common_terms(desired_object_pose, desired_object_twist, paired_eef_poses_world, paired_eef_twists_world, estimate.grasp_transforms)
        jacobian = _array(own_jacobian, (6, 6), "own_jacobian")
        bias = _array(own_bias_nominal, (6,), "own_bias_nominal")
        static_contacts = minimum_norm_static_contacts(estimate.grasp_blocks_est, estimate.payload_mass_est, self.config.gravity_magnitude)
        tau_static = jacobian.T @ static_contacts[arm]
        tau_feedback = jacobian.T @ (terms["u_C"] / SQRT2)
        return {**terms, "static_contact": static_contacts[arm], "tau_static": tau_static, "tau_feedback": tau_feedback, "tau_nominal": bias + tau_static + tau_feedback}


# Moving-base nominal arm model
PROJECT_MOTION_ORDER = "[vx,vy,vz,wx,wy,wz]"
PROJECT_WRENCH_ORDER = "[Fx,Fy,Fz,Tx,Ty,Tz]"
PINOCCHIO_SPATIAL_ORDER = "Pinocchio 4.1 Python vector: [linear,angular] / [force,torque]"

ARM_JOINT_NAMES = (
    tuple(f"joint{i}_left" for i in range(1, 7)),
    tuple(f"joint{i}_left_2" for i in range(1, 7)),
)
ARM_ROOT_BODIES = ("arm_base_link_left", "arm_base_link_left_2")
GRIPPER_ROOT_BODIES = ("base_gripper_left", "base_gripper_left_2")
EEF_FRAME_OFFSETS = (np.array([0.0, 0.0, 0.2]), np.array([0.0, 0.0, 0.2]))


def pin_motion_to_project(vector: Sequence[float]) -> np.ndarray:
    """Expose Pinocchio 4.1 motion vectors in project linear-angular order."""

    value = np.asarray(vector, dtype=np.float64).reshape(6)
    return value.copy()


def project_motion_to_pin(vector: Sequence[float]) -> np.ndarray:
    """Convert project linear-angular to Pinocchio 4.1 vector order."""

    value = np.asarray(vector, dtype=np.float64).reshape(6)
    return value.copy()


def pin_force_to_project(vector: Sequence[float]) -> np.ndarray:
    """Expose Pinocchio 4.1 force vectors in project force-torque order."""

    return pin_motion_to_project(vector)


def project_force_to_pin(vector: Sequence[float]) -> np.ndarray:
    """Convert project force-torque to Pinocchio 4.1 vector order."""

    return project_motion_to_pin(vector)


def pin_jacobian_to_project(jacobian: np.ndarray) -> np.ndarray:
    """Validate/copy Pinocchio 4.1 Jacobian rows as world [linear, angular]."""

    value = np.asarray(jacobian, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != 6:
        raise ValueError(f"Jacobian must have six rows, got {value.shape}")
    return value.copy()


def _block_diag(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    result = np.zeros((left.shape[0] + right.shape[0], left.shape[1] + right.shape[1]))
    result[: left.shape[0], : left.shape[1]] = left
    result[left.shape[0] :, left.shape[1] :] = right
    return result


@dataclass(frozen=True)
class PinocchioArmEvaluation:
    mass_qq: np.ndarray
    mass_qbase: np.ndarray
    nonlinear_q: np.ndarray
    jacobian_base: np.ndarray
    jacobian_q: np.ndarray
    frame_bias_acceleration: np.ndarray
    eef_pose_world: np.ndarray
    eef_twist_world: np.ndarray
    sensor_position_world: np.ndarray
    sensor_rotation_world: np.ndarray


class MovingBasePinocchioArm:
    """One free-flyer arm built from static MJCF nominal parameters.

    Free-flyer generalized acceleration follows Pinocchio 4.1's tangent convention:
    a local-frame spatial acceleration ordered linear then angular.  The
    omitted joint-dynamics term is therefore ``-M_qbase @ a_base_pin``.  The
    project-facing base twist is world aligned and ordered linear then angular.
    """

    def __init__(
        self,
        xml_path: str | Path,
        arm_root_body: str,
        joint_names: Sequence[str],
        gripper_root_body: str,
        eef_offset_from_last_joint: Sequence[float],
        gravity_world: Sequence[float] = (0.0, 0.0, -9.81),
    ) -> None:
        fixed = PinocchioArmDynamics(
            xml_path=xml_path,
            arm_root_body=arm_root_body,
            joint_names=joint_names,
            fixed_body_subtrees=(gripper_root_body,),
        )
        self.model, self._joint_ids = self._float_model(fixed)
        self.data = self.model.createData()
        self.model.gravity.linear = np.asarray(gravity_world, dtype=np.float64).reshape(3)
        self.joint_names = tuple(joint_names)
        self._joint_armatures = fixed._joint_armatures.copy()
        self._q_indices = np.asarray([self.model.idx_qs[joint] for joint in self._joint_ids], dtype=int)
        self._v_indices = np.asarray([self.model.idx_vs[joint] for joint in self._joint_ids], dtype=int)
        last_joint = int(self._joint_ids[-1])
        self.eef_frame_id = int(
            self.model.addFrame(
                pin.Frame(
                    f"{arm_root_body}_eef",
                    last_joint,
                    0,
                    pin.SE3(np.eye(3), np.asarray(eef_offset_from_last_joint, dtype=np.float64).reshape(3)),
                    pin.FrameType.OP_FRAME,
                )
            )
        )
        self.sensor_frame_id = int(
            self.model.addFrame(
                pin.Frame(
                    f"{arm_root_body}_sensor",
                    last_joint,
                    0,
                    pin.SE3.Identity(),
                    pin.FrameType.OP_FRAME,
                )
            )
        )
        self.data = self.model.createData()

    @staticmethod
    def _float_model(fixed: PinocchioArmDynamics):
        source = fixed.model
        model = pin.Model()
        root = int(model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "observable_base"))
        model.appendBodyToJoint(root, source.inertias[0], pin.SE3.Identity())
        mapping = {0: root}
        joint_ids = []
        for old_joint in range(1, source.njoints):
            parent = mapping[int(source.parents[old_joint])]
            new_joint = int(
                model.addJoint(
                    parent,
                    source.joints[old_joint],
                    source.jointPlacements[old_joint],
                    source.names[old_joint],
                )
            )
            model.appendBodyToJoint(new_joint, source.inertias[old_joint], pin.SE3.Identity())
            mapping[old_joint] = new_joint
            joint_ids.append(new_joint)
        return model, tuple(joint_ids)

    def configuration(self, base_pose_world: Sequence[float], q_arm: Sequence[float]) -> np.ndarray:
        pose = np.asarray(base_pose_world, dtype=np.float64).reshape(7)
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(6)
        configuration = np.asarray(pin.neutral(self.model), dtype=np.float64)
        configuration[:3] = pose[:3]
        configuration[3:7] = np.r_[pose[4:7], pose[3]]
        configuration[self._q_indices] = q_arm
        return configuration

    @staticmethod
    def base_velocity_pin(base_pose_world: Sequence[float], base_twist_world: Sequence[float]) -> np.ndarray:
        rotation = quat2mat(np.asarray(base_pose_world, dtype=np.float64).reshape(7)[3:])
        twist = np.asarray(base_twist_world, dtype=np.float64).reshape(6)
        return np.r_[rotation.T @ twist[:3], rotation.T @ twist[3:]]

    @staticmethod
    def base_coordinate_map(base_pose_world: Sequence[float]) -> np.ndarray:
        """Map world project base twist to Pinocchio local tangent velocity."""

        rotation_world_base = quat2mat(np.asarray(base_pose_world, dtype=np.float64).reshape(7)[3:])
        rotation_base_world = rotation_world_base.T
        result = np.zeros((6, 6), dtype=np.float64)
        result[:3, :3] = rotation_base_world
        result[3:, 3:] = rotation_base_world
        return result

    def state_vectors(self, base_pose_world, base_twist_world, q_arm, dq_arm) -> tuple[np.ndarray, np.ndarray]:
        configuration = self.configuration(base_pose_world, q_arm)
        velocity = np.zeros(self.model.nv, dtype=np.float64)
        velocity[:6] = self.base_velocity_pin(base_pose_world, base_twist_world)
        velocity[self._v_indices] = np.asarray(dq_arm, dtype=np.float64).reshape(6)
        return configuration, velocity

    def evaluate(self, base_pose_world, base_twist_world, q_arm, dq_arm) -> PinocchioArmEvaluation:
        configuration, velocity = self.state_vectors(base_pose_world, base_twist_world, q_arm, dq_arm)
        mass = np.asarray(pin.crba(self.model, self.data, configuration), dtype=np.float64)
        mass = np.triu(mass) + np.triu(mass, 1).T
        mass[self._v_indices, self._v_indices] += self._joint_armatures
        nonlinear = np.asarray(pin.nonLinearEffects(self.model, self.data, configuration, velocity), dtype=np.float64)

        pin.computeJointJacobians(self.model, self.data, configuration)
        pin.updateFramePlacements(self.model, self.data)
        jacobian_pin = np.asarray(
            pin.getFrameJacobian(self.model, self.data, self.eef_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED),
            dtype=np.float64,
        )
        jacobian_project = pin_jacobian_to_project(jacobian_pin)
        base_map = self.base_coordinate_map(base_pose_world)
        jacobian_base = jacobian_project[:, :6] @ base_map
        jacobian_q = jacobian_project[:, self._v_indices]

        zero_acceleration = np.zeros(self.model.nv, dtype=np.float64)
        pin.forwardKinematics(self.model, self.data, configuration, velocity, zero_acceleration)
        pin.updateFramePlacements(self.model, self.data)
        bias_motion = pin.getFrameClassicalAcceleration(
            self.model,
            self.data,
            self.eef_frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        frame_bias = pin_motion_to_project(bias_motion.vector)
        frame_pose = self.data.oMf[self.eef_frame_id]
        sensor_pose = self.data.oMf[self.sensor_frame_id]
        eef_pose = np.r_[frame_pose.translation, mat2quat(frame_pose.rotation)]
        eef_twist = jacobian_base @ np.asarray(base_twist_world, dtype=np.float64) + jacobian_q @ np.asarray(dq_arm, dtype=np.float64)
        return PinocchioArmEvaluation(
            mass_qq=mass[np.ix_(self._v_indices, self._v_indices)].copy(),
            mass_qbase=mass[np.ix_(self._v_indices, np.arange(6))].copy(),
            nonlinear_q=nonlinear[self._v_indices].copy(),
            jacobian_base=jacobian_base,
            jacobian_q=jacobian_q,
            frame_bias_acceleration=frame_bias,
            eef_pose_world=eef_pose,
            eef_twist_world=eef_twist,
            sensor_position_world=sensor_pose.translation.copy(),
            sensor_rotation_world=sensor_pose.rotation.copy(),
        )

    def frame_twist(self, configuration: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        pin.computeJointJacobians(self.model, self.data, configuration)
        pin.updateFramePlacements(self.model, self.data)
        jacobian = pin.getFrameJacobian(
            self.model, self.data, self.eef_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return pin_jacobian_to_project(jacobian) @ np.asarray(velocity, dtype=np.float64)


# Relative admittance and causal wrench packet
def _vector(value: Sequence[float], name: str, *, size: int = 6, nonnegative: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(size).copy()
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if nonnegative and np.any(array < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return array


@dataclass(frozen=True)
class RelativeComplianceConfig:
    """Frozen V1.1 relative-layer parameters (per axis, world frame)."""

    axis_mask: np.ndarray
    deadzone: np.ndarray
    lowpass_cutoff_hz: np.ndarray
    admittance_mass: np.ndarray
    admittance_damping: np.ndarray
    admittance_stiffness: np.ndarray
    kp_relative: np.ndarray
    kd_relative: np.ndarray
    displacement_limit: np.ndarray
    velocity_limit: np.ndarray
    wrench_sign: float = 1.0
    label: str = "V1_1_RELATIVE_COMPLIANCE"

    def __post_init__(self) -> None:
        for name in ("axis_mask", "deadzone", "lowpass_cutoff_hz", "admittance_mass",
                     "admittance_damping", "admittance_stiffness", "kp_relative",
                     "kd_relative", "displacement_limit", "velocity_limit"):
            object.__setattr__(self, name, _vector(getattr(self, name), name))
        mask = np.asarray(self.axis_mask)
        if not np.all((mask == 0.0) | (mask == 1.0)):
            raise ValueError("axis_mask entries must be 0 or 1")
        if np.any(self.admittance_mass <= 0.0):
            raise ValueError("admittance mass must be positive")
        if np.any(self.displacement_limit <= 0.0) or np.any(self.velocity_limit <= 0.0):
            raise ValueError("displacement/velocity limits must be positive")
        if float(self.wrench_sign) not in (-1.0, 1.0):
            raise ValueError("wrench_sign must be -1 or +1")

    @classmethod
    def from_bandwidth(
        cls, *, axis_mask: Sequence[float], deadzone: Sequence[float],
        lowpass_cutoff_hz: Sequence[float], admittance_mass: Sequence[float],
        bandwidth_hz: Sequence[float], damping_ratio: Sequence[float],
        kp_relative: Sequence[float], kd_relative: Sequence[float],
        displacement_limit: Sequence[float], velocity_limit: Sequence[float],
        wrench_sign: float = 1.0, label: str = "V1_1_RELATIVE_COMPLIANCE",
    ) -> "RelativeComplianceConfig":
        """K_A = M_A w_A^2 and D_A = 2 zeta_A M_A w_A, per axis."""
        mass = _vector(admittance_mass, "admittance_mass")
        omega = 2.0 * np.pi * _vector(bandwidth_hz, "bandwidth_hz")
        zeta = _vector(damping_ratio, "damping_ratio", nonnegative=True)
        if np.any(omega <= 0.0):
            raise ValueError("admittance bandwidth must be positive")
        return cls(
            axis_mask=_vector(axis_mask, "axis_mask"), deadzone=_vector(deadzone, "deadzone"),
            lowpass_cutoff_hz=_vector(lowpass_cutoff_hz, "lowpass_cutoff_hz"),
            admittance_mass=mass, admittance_damping=2.0 * zeta * mass * omega,
            admittance_stiffness=mass * omega**2,
            kp_relative=_vector(kp_relative, "kp_relative"),
            kd_relative=_vector(kd_relative, "kd_relative"),
            displacement_limit=_vector(displacement_limit, "displacement_limit"),
            velocity_limit=_vector(velocity_limit, "velocity_limit"),
            wrench_sign=float(wrench_sign), label=str(label),
        )


@dataclass
class RelativeComplianceState:
    """Integrator state of one arm's copy of the relative layer."""

    delta_x: np.ndarray = field(default_factory=lambda: np.zeros(6))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(6))
    filtered_wrench: np.ndarray = field(default_factory=lambda: np.zeros(6))
    reference_offset: np.ndarray = field(default_factory=lambda: np.zeros(6))
    active: bool = False


class RelativeComplianceLayer:
    """Deterministic 1 kHz relative admittance plus weak relative PD."""

    def __init__(self, config: RelativeComplianceConfig) -> None:
        self.config = config
        self.state = RelativeComplianceState()
        self.gate_off_count = 0
        self.gate_rising_count = 0
        self.gate_falling_count = 0

    def _deadzone(self, value: np.ndarray) -> np.ndarray:
        threshold = self.config.deadzone
        return np.sign(value) * np.maximum(np.abs(value) - threshold, 0.0)

    def _lowpass(self, value: np.ndarray, dt: float) -> np.ndarray:
        alpha = np.clip(2.0 * np.pi * self.config.lowpass_cutoff_hz * dt, 0.0, 1.0)
        bypass = self.config.lowpass_cutoff_hz <= 0.0
        smoothed = self.state.filtered_wrench + alpha * (value - self.state.filtered_wrench)
        self.state.filtered_wrench = np.where(bypass, value, smoothed)
        return self.state.filtered_wrench.copy()

    def _integrate(self, wrench_ex: np.ndarray, dt: float) -> None:
        acceleration = (
            wrench_ex - self.config.admittance_damping * self.state.velocity
            - self.config.admittance_stiffness * self.state.delta_x
        ) / self.config.admittance_mass
        self.state.velocity = np.clip(
            self.state.velocity + dt * acceleration,
            -self.config.velocity_limit, self.config.velocity_limit,
        )
        self.state.delta_x = np.clip(
            self.state.delta_x + dt * self.state.velocity,
            -self.config.displacement_limit, self.config.displacement_limit,
        )

    def reset(self) -> None:
        self.state = RelativeComplianceState()
        self.gate_off_count = 0
        self.gate_rising_count = 0
        self.gate_falling_count = 0

    def update(
        self, *, dt: float, relative_wrench: Sequence[float], relative_error: Sequence[float],
        relative_twist_error: Sequence[float], gate: bool,
    ) -> dict[str, Any]:
        """Advance one control tick.

        ``relative_error`` / ``relative_twist_error`` are the H-relative EEF
        errors ``e_R`` / ``V_R`` of the frozen V1 common-term computation; the
        relative reference is ``x_R,d = x_R,0 + dx_R`` in that error coordinate.
        """
        wrench = _vector(relative_wrench, "relative_wrench")
        error = _vector(relative_error, "relative_error")
        twist_error = _vector(relative_twist_error, "relative_twist_error")
        gate = bool(gate)
        filtered = self._lowpass(wrench, dt)
        wrench_ex = self.config.wrench_sign * self._deadzone(self.config.axis_mask * filtered)
        gate_event: str | None = None
        freshly_enabled = False
        if gate and not self.state.active:
            # Bumpless re-enable: dx_R / V_A stay continuous, x_R,0 is chosen so u_R == 0 now.
            selected = self.config.axis_mask > 0.0
            self.state.reference_offset = np.where(selected, error - self.state.delta_x, self.state.reference_offset)
            self.state.velocity = np.where(selected, twist_error, self.state.velocity)
            self.state.active = True
            self.gate_rising_count += 1
            gate_event = "rising"
            freshly_enabled = True
        elif not gate and self.state.active:
            self.state.active = False
            self.gate_falling_count += 1
            gate_event = "falling"
        if freshly_enabled:
            # Exact bumpless hand-over: the state was re-seeded above, so this tick commands zero
            # and integration starts on the next tick.
            pass
        elif gate:
            self._integrate(wrench_ex, dt)
        else:
            self.gate_off_count += 1
            self._integrate(np.zeros(6), dt)  # gate closed: state decays smoothly, no hard reset
        if not gate:
            u_r = np.zeros(6)
        else:
            reference_error = self.state.reference_offset + self.state.delta_x
            u_r = (-self.config.kp_relative * (error - reference_error)
                   - self.config.kd_relative * (twist_error - self.state.velocity))
        # The selection mask owns the channel: masked axes never command a relative wrench,
        # in any mode (off / shadow / applied).
        u_r = self.config.axis_mask * u_r
        return {
            "u_R": u_r,
            "w_R_ex": wrench_ex,
            "w_R_filtered": filtered,
            "delta_x_R": self.state.delta_x.copy(),
            "V_A": self.state.velocity.copy(),
            "reference_error": self.state.reference_offset + self.state.delta_x,
            "relative_error": error.copy(),
            "relative_twist_error": twist_error.copy(),
            "gate": gate,
            "gate_event": gate_event,
            "delta_x_saturated": np.isclose(np.abs(self.state.delta_x), self.config.displacement_limit, atol=1e-12),
            "V_A_saturated": np.isclose(np.abs(self.state.velocity), self.config.velocity_limit, atol=1e-12),
        }


@dataclass(frozen=True)
class MinimalEEFWrenchPacket:
    """100 Hz cross-arm packet carrying only the estimated EEF wrench."""

    sequence_id: int
    tick: int
    timestamp: float
    sender_arm: int
    wrench_world: np.ndarray

    def __post_init__(self) -> None:
        if self.sequence_id < 0 or self.tick < 0 or self.sender_arm not in (0, 1):
            raise ValueError("invalid wrench packet header")
        if not np.isfinite(self.timestamp):
            raise ValueError("invalid wrench packet timestamp")
        object.__setattr__(self, "wrench_world", _vector(self.wrench_world, "wrench_world"))

    @property
    def payload_float64_count(self) -> int:
        return 6

    @property
    def wire_bytes(self) -> int:
        return 8 * self.payload_float64_count + 32


@dataclass(frozen=True)
class SmoothedEEFWrenchView:
    wrench_world: np.ndarray
    target_packet_tick: int
    local_tick: int
    interpolation_fraction: float
    smoothstep_fraction: float


class CausalWrenchSmoother:
    """Causal 5 ms smoothstep reconstruction of the peer's estimated wrench."""

    def __init__(self, smoothing_ticks: int) -> None:
        if int(smoothing_ticks) != smoothing_ticks or smoothing_ticks < 0:
            raise ValueError("smoothing_ticks must be a nonnegative integer")
        self.smoothing_ticks = int(smoothing_ticks)
        self._old_wrench: np.ndarray | None = None
        self._target_packet: MinimalEEFWrenchPacket | None = None
        self._arrival_tick: int | None = None
        self.receive_count = 0
        self.future_packet_access_count = 0
        self.remote_current_access_count = 0

    @staticmethod
    def _smoothstep(alpha: float) -> float:
        value = float(np.clip(alpha, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def _sample_array(self, local_tick: int) -> tuple[np.ndarray, float, float]:
        if self._target_packet is None or self._arrival_tick is None or self._old_wrench is None:
            raise RuntimeError("smoother has not received an initial packet")
        if local_tick < self._arrival_tick:
            self.future_packet_access_count += 1
            raise ValueError("local tick precedes last packet arrival")
        alpha = 1.0 if self.smoothing_ticks == 0 else float(np.clip(
            (local_tick - self._arrival_tick) / self.smoothing_ticks, 0.0, 1.0,
        ))
        fraction = self._smoothstep(alpha)
        wrench = (1.0 - fraction) * self._old_wrench + fraction * self._target_packet.wrench_world
        return wrench, alpha, fraction

    def receive(self, packet: MinimalEEFWrenchPacket, local_tick: int) -> None:
        if packet.tick > local_tick:
            self.future_packet_access_count += 1
            raise ValueError("cannot receive a future packet")
        if self._target_packet is None:
            current = packet.wrench_world.copy()
        else:
            current, _, _ = self._sample_array(local_tick)
        self._old_wrench = current
        self._target_packet = packet
        self._arrival_tick = int(local_tick)
        self.receive_count += 1

    def sample(self, local_tick: int) -> SmoothedEEFWrenchView:
        wrench, alpha, fraction = self._sample_array(local_tick)
        assert self._target_packet is not None
        return SmoothedEEFWrenchView(wrench, self._target_packet.tick, int(local_tick), alpha, fraction)


def _split_pair(values: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape[-2:] != (2, 6):
        raise ValueError(f"expected trailing (2, 6) dimension, got {array.shape}")
    return array[..., 0, :], array[..., 1, :]


def h_relative_common(values: Sequence[Sequence[float]]) -> np.ndarray:
    """H-relative common component of two 6D quantities (batch friendly)."""
    first, second = _split_pair(values)
    return (first + second) / SQRT2


def h_relative_relative(values: Sequence[Sequence[float]]) -> np.ndarray:
    """H-relative relative component of two 6D quantities (``w_R`` convention, batch friendly)."""
    first, second = _split_pair(values)
    return (first - second) / SQRT2


__all__ = [
    "WRENCH_COMPONENT_ORDER", "SQRT2", "RelativeComplianceConfig", "RelativeComplianceState",
    "RelativeComplianceLayer", "MinimalEEFWrenchPacket", "SmoothedEEFWrenchView",
    "CausalWrenchSmoother", "h_relative_common", "h_relative_relative",
]


# V3 object-inertia NTSMC and self-inertia execution helpers
def regularized_terminal_map(
    error: Sequence[float], *, alpha: float, epsilon: float, error_scale: Sequence[float],
) -> np.ndarray:
    """Dimensionally consistent regularized signed fractional terminal map."""
    value = np.asarray(error, dtype=np.float64).reshape(6)
    scale = np.asarray(error_scale, dtype=np.float64).reshape(6)
    normalized = value / scale
    return scale * normalized / (np.abs(normalized) + float(epsilon)) ** (1.0 - float(alpha))


GRASP_LENGTH_M = 0.22105196106091546
H_C = np.c_[np.eye(6), np.eye(6)] / SQRT2
S_V = np.diag([1 / GRASP_LENGTH_M] * 3 + [1.0] * 3)

def skew(radius: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(radius, dtype=float).reshape(3)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def common_kinematics(estimate, object_omega: np.ndarray | None = None):
    """H_C B and analytic derivative, both referred to the estimated payload COM."""
    pose = np.asarray(estimate.object_pose_est)
    rotation = quat2mat(pose[3:])
    grasps = np.asarray(estimate.grasp_transforms)
    radii = pose[:3] + (rotation @ grasps[:, :3].T).T - np.asarray(estimate.payload_COM_est)
    blocks = []
    derivatives = []
    for radius in radii:
        block = np.eye(6)
        block[:3, 3:] = -skew(radius)
        blocks.append(block)
        derivative = np.zeros((6, 6))
        if object_omega is not None:
            derivative[:3, 3:] = -skew(np.cross(object_omega, radius))
        derivatives.append(derivative)
    transform = H_C @ np.vstack(blocks)
    transform_dot = H_C @ np.vstack(derivatives)
    duality = np.asarray(estimate.G_est) @ H_C.T - transform.T
    return transform, transform_dot, float(np.max(np.abs(duality)))


def terminal_jacobian(error: np.ndarray, alpha: float, epsilon: float, scale: np.ndarray) -> np.ndarray:
    z = np.abs(np.asarray(error) / scale)
    return (epsilon + alpha*z) * (z + epsilon)**(alpha - 2.0)


def desired_common_acceleration(pose: np.ndarray, twist: np.ndarray, acceleration: np.ndarray,
                                grasps: np.ndarray) -> np.ndarray:
    rotation = quat2mat(pose[3:])
    omega, alpha = twist[3:], acceleration[3:]
    values = []
    for grasp in grasps:
        radius = rotation @ grasp[:3]
        values.append(np.r_[acceleration[:3] + np.cross(alpha, radius)
                            + np.cross(omega, np.cross(omega, radius)), alpha])
    return (values[0]+values[1])/SQRT2


def object_inertia_command(estimate, common_twist: np.ndarray, common_equivalent_accel: np.ndarray,
                           reaching_effort: np.ndarray, body_inertia: np.ndarray) -> dict:
    """a_C → nominal COM Newton-Euler wrench → common effort; no arm inertia input."""
    transform, _, duality = common_kinematics(estimate)
    scaled = S_V @ transform @ np.linalg.solve(S_V, np.eye(6))
    singular = np.linalg.svd(scaled, compute_uv=False)
    if singular[-1] <= 0 or not np.all(np.isfinite(singular)):
        raise RuntimeError("rank-deficient/nonfinite common-to-object transform")
    condition = float(singular[0]/singular[-1])
    if condition > 2.0 or duality > 1e-9:
        raise RuntimeError(f"common/object transform or G duality invalid: kappa={condition}, residual={duality}")
    common_twist = np.asarray(common_twist, dtype=float).reshape(6)
    object_twist = np.linalg.solve(transform, common_twist)
    _, transform_dot, _ = common_kinematics(estimate, object_twist[3:])
    dot_term = transform_dot @ object_twist
    rotation = quat2mat(np.asarray(estimate.object_pose_est)[3:])
    inertia_world = rotation @ np.asarray(body_inertia) @ rotation.T
    inertia_world = 0.5*(inertia_world+inertia_world.T)
    mass = float(estimate.payload_mass_est)
    object_mass = np.zeros((6, 6))
    object_mass[:3, :3] = mass*np.eye(3)
    object_mass[3:, 3:] = inertia_world
    mass_eigen = np.linalg.eigvalsh(object_mass)
    if not np.all(np.isfinite(mass_eigen)) or np.min(mass_eigen) <= 0:
        raise RuntimeError("invalid nominal payload inertia")
    inverse_transform = np.linalg.solve(transform, np.eye(6))
    common_mass = inverse_transform.T @ object_mass @ inverse_transform
    symmetry = float(np.max(np.abs(common_mass-common_mass.T)))
    common_mass = 0.5*(common_mass+common_mass.T)
    common_eigen = np.linalg.eigvalsh(common_mass)
    if not np.all(np.isfinite(common_eigen)) or np.min(common_eigen) <= 0:
        raise RuntimeError("invalid common payload inertia")
    reaching_accel = np.linalg.solve(common_mass, reaching_effort)
    common_accel = np.asarray(common_equivalent_accel).reshape(6) + reaching_accel
    object_accel = np.linalg.solve(transform, common_accel-dot_term)
    omega = object_twist[3:]
    desired_wrench = np.r_[mass*object_accel[:3],
                           inertia_world @ object_accel[3:] + np.cross(omega, inertia_world @ omega)]
    common_effort = np.linalg.solve(transform.T, desired_wrench)
    if not np.all(np.isfinite(np.r_[common_accel, object_accel, desired_wrench, common_effort])):
        raise RuntimeError("nonfinite object-inertia command")
    return {"T_C":transform, "T_C_dot":transform_dot, "T_C_rank":int(np.linalg.matrix_rank(transform)),
            "T_C_condition_scaled":condition, "T_C_G_duality_residual":duality,
            "T_C_singular_values":np.linalg.svd(transform,compute_uv=False),
            "M_oW":object_mass, "M_oW_eigenvalues":mass_eigen,
            "D_oC":common_mass, "D_oC_diag":np.diag(common_mass),
            "D_oC_eigenvalues":common_eigen, "D_oC_symmetry_residual":symmetry,
            "delta_a_C_reach":reaching_accel, "a_C_star":common_accel,
            "V_o":object_twist, "a_o_star":object_accel, "dotT_V_o":dot_term,
            "W_o_desired":desired_wrench, "u_C_desired":common_effort}


def rigid_grasp_acceleration(estimate, object_acceleration: np.ndarray,
                             object_twist: np.ndarray, arm: int) -> np.ndarray:
    """Map world classical COM acceleration to the selected rigid grasp EEF.

    common_kinematics and the Newton-Euler command both refer to the COM.
    Grasp transforms refer to the object origin O, so their world positions
    must be measured from payload_COM_est before transporting acceleration.
    Desired O-to-EEF reference generation uses its own unchanged O radius.
    """
    pose = np.asarray(estimate.object_pose_est, dtype=float)
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    radius = (pose[:3] + rotation @ np.asarray(estimate.grasp_transforms[arm, :3], dtype=float)
              - np.asarray(estimate.payload_COM_est, dtype=float))
    acceleration = np.asarray(object_acceleration, dtype=float)
    alpha = acceleration[3:]
    omega = np.asarray(object_twist, dtype=float)[3:]
    return np.r_[acceleration[:3] + np.cross(alpha, radius)
                 + np.cross(omega, np.cross(omega, radius)), alpha]


def damped_minimum_norm(jacobian: np.ndarray, acceleration: np.ndarray, damping: float = 0.03) -> np.ndarray:
    """Damped J# acceleration solve; no explicit matrix inverse is used."""
    jacobian = np.asarray(jacobian, dtype=float).reshape(6, 6)
    rhs = np.asarray(acceleration, dtype=float).reshape(6)
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping ** 2 * np.eye(6), rhs)


def self_inertia_terms(evaluation, eef_acceleration: np.ndarray, enabled: bool,
                       damping: float = 0.03) -> dict[str, np.ndarray]:
    """Compute local qdd* and M(q)qdd*; disabled mode is an exact zero contribution."""
    if not enabled:
        zeros = np.zeros(6)
        return {"qdd_star": zeros.copy(), "tau_self": zeros.copy(),
                "task_accel_reconstruction_residual": zeros.copy(),
                "a_bias": zeros.copy()}
    a_star = np.asarray(eef_acceleration, dtype=float).reshape(6)
    a_bias = np.asarray(evaluation.frame_bias_acceleration, dtype=float).reshape(6)
    qdd_star = damped_minimum_norm(evaluation.jacobian_q, a_star - a_bias, damping)
    tau_self = np.asarray(evaluation.mass_qq, dtype=float) @ qdd_star
    residual = evaluation.jacobian_q @ qdd_star + a_bias - a_star
    return {"qdd_star": qdd_star, "tau_self": tau_self,
            "task_accel_reconstruction_residual": residual, "a_bias": a_bias}


@dataclass(frozen=True)
class V3Config:
    """Frozen object NTSMC and 3 Hz reaching-only self-inertia parameters."""

    alpha: float
    epsilon: float
    error_scale: np.ndarray
    lambda1: np.ndarray
    lambda2: np.ndarray
    kr: np.ndarray
    ks: np.ndarray
    phi: np.ndarray
    body_inertia: np.ndarray
    control_dt: float = 0.001
    reach_cutoff_hz: float = 3.0
    jacobian_damping: float = 0.03

    def __post_init__(self):
        for name in ("error_scale", "lambda1", "lambda2", "kr", "ks", "phi"):
            object.__setattr__(self, name, _array(getattr(self, name), (6,), name, immutable=True))
        object.__setattr__(self, "body_inertia", _array(self.body_inertia, (3, 3), "body_inertia", immutable=True))
        if self.control_dt <= 0 or self.reach_cutoff_hz <= 0 or self.jacobian_damping <= 0:
            raise ValueError("control_dt, reach_cutoff_hz and jacobian_damping must be positive")


class ReachBandlimitedSelfInertiaV3(DeployableCommonPD):
    """V3 common object wrench plus local, 3 Hz reaching-filtered arm inertia.

    Each arm call consumes its own Pinocchio evaluation and owns its 3 Hz
    reaching-filter state. No total-torque filter or limiter is applied;
    filter updates do not depend on the other arm's call order or state.
    """

    def __init__(self, pd_config: CommonPDConfig, v3_config: V3Config):
        super().__init__(pd_config)
        self.v3 = v3_config
        self.reach_filter_state_by_arm: dict[int, np.ndarray] = {}
        self.reach_filter_alpha = 1.0 - np.exp(-2.0 * np.pi * v3_config.reach_cutoff_hz * v3_config.control_dt)
        self.tick = 0

    def local(self, *, desired_object_acceleration: Sequence[float],
              arm_evaluation: PinocchioArmEvaluation, **kwargs) -> dict[str, Any]:
        result = super().local(**kwargs)
        cfg = self.v3
        arm = int(kwargs["arm"])
        error = -result["common_error"]
        velocity = result["common_twist_error"]
        psi = regularized_terminal_map(error, alpha=cfg.alpha, epsilon=cfg.epsilon,
                                       error_scale=cfg.error_scale)
        jpsi = terminal_jacobian(error, cfg.alpha, cfg.epsilon, cfg.error_scale)
        sliding = velocity + cfg.lambda1 * error + cfg.lambda2 * psi
        u_reach = -cfg.kr * sliding - cfg.ks * np.clip(sliding / cfg.phi, -1, 1)
        desired_accel = desired_common_acceleration(
            np.asarray(kwargs["desired_object_pose"]), np.asarray(kwargs["desired_object_twist"]),
            np.asarray(desired_object_acceleration), kwargs["estimate"].grasp_transforms)
        equivalent = desired_accel - (cfg.lambda1 + cfg.lambda2 * jpsi) * velocity
        paired_twists = np.asarray(kwargs["paired_eef_twists_world"])
        common_twist = (paired_twists[0] + paired_twists[1]) / SQRT2
        command = object_inertia_command(kwargs["estimate"], common_twist, equivalent,
                                         u_reach, cfg.body_inertia)
        effort = command["u_C_desired"]
        raw_reach = np.asarray(command["delta_a_C_reach"], dtype=float)
        previous_reach = self.reach_filter_state_by_arm.get(arm)
        if previous_reach is None:
            self.reach_filter_state_by_arm[arm] = raw_reach.copy()
        else:
            self.reach_filter_state_by_arm[arm] = (previous_reach
                + self.reach_filter_alpha * (raw_reach - previous_reach))
        filtered_reach = self.reach_filter_state_by_arm[arm].copy()
        a_c_self = equivalent + filtered_reach
        a_o_self = np.linalg.solve(command["T_C"], a_c_self - command["T_C_dot"] @ command["V_o"])
        a_eef_self = rigid_grasp_acceleration(kwargs["estimate"], a_o_self, command["V_o"], arm)
        terms = self_inertia_terms(arm_evaluation, a_eef_self, True, cfg.jacobian_damping)
        tau_self = terms["tau_self"]
        if not np.all(np.isfinite(np.r_[a_eef_self, terms["a_bias"], terms["qdd_star"], tau_self])):
            raise RuntimeError("nonfinite V3 self-inertia command")
        payload_static = np.asarray(result["tau_static"], dtype=float).copy()
        contact_torque = np.asarray(kwargs["own_jacobian"]).T @ (effort / SQRT2)
        result.update(u_P=effort, u_D=np.zeros(6), u_C=effort,
                      tau_static=payload_static + tau_self,
                      tau_static_payload=payload_static, tau_self=tau_self,
                      tau_contact_desired=contact_torque, tau_feedback=contact_torque,
                      tau_nominal=np.asarray(kwargs["own_bias_nominal"]) + payload_static + tau_self + contact_torque)
        result["v3_probe"] = {
            "e_C": error, "V_tilde_C": velocity, "psi": psi, "Jpsi": jpsi,
            "s_C": sliding, "a_C_desired": desired_accel, "a_C_eq": equivalent,
            "u_reach": u_reach, "V_C": common_twist, **command,
            "delta_a_C_reach_filtered": filtered_reach, "a_C_self": a_c_self,
            "a_eef_self": a_eef_self, "a_bias": terms["a_bias"],
            "qdd_star": terms["qdd_star"], "tau_self": tau_self,
            "tau_static_payload": payload_static,
            "tau_contact_desired": contact_torque,
            "task_accel_reconstruction_residual": terms["task_accel_reconstruction_residual"],
        }
        if arm == 1:
            self.tick += 1
        return result


# RBF-V3 local arm execution: frozen normalized feature map and projected update.
class AdaptiveAbortError(RuntimeError):
    """Raised when the proposed local correction exceeds the safety budget."""


def _finite(value: Sequence[float], shape: tuple[int, ...], name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64).reshape(shape).copy()
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class FrozenTanhNormalizer:
    """Fixed robust normalization; unlike min/max it has no online state."""

    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64).reshape(-1).copy()
        scale = np.asarray(self.scale, dtype=np.float64).reshape(-1).copy()
        if center.shape != scale.shape or not np.all(np.isfinite(center)):
            raise ValueError("invalid normalizer center")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("normalizer scales must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)

    def transform(self, value: Sequence[float]) -> np.ndarray:
        raw = np.asarray(value, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(self.center.shape)
        elif raw.ndim < 1 or raw.shape[-1] != len(self.center):
            raise ValueError("normalizer input has the wrong feature dimension")
        if not np.all(np.isfinite(raw)):
            raise ValueError("normalizer input must be finite")
        return np.tanh((raw - self.center) / self.scale)

    def diagnostics(self, value: Sequence[float]) -> dict[str, Any]:
        raw = np.asarray(value, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(self.center.shape)
        elif raw.ndim < 1 or raw.shape[-1] != len(self.center):
            raise ValueError("normalizer input has the wrong feature dimension")
        normalized = self.transform(raw)
        return {
            "raw": raw.copy(), "normalized": normalized,
            "saturation_proximity": float(np.mean(np.abs(normalized) > 0.95)),
            "unbounded_distance": np.abs((raw - self.center) / self.scale),
        }


def deterministic_kmeans_pp(samples: np.ndarray, count: int, seed: int = 0,
                             iterations: int = 60) -> np.ndarray:
    """Deterministic manifold centres; never samples a hypercube."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or len(x) < count or count < 1 or not np.all(np.isfinite(x)):
        raise ValueError("samples must contain at least count finite rows")
    rng = np.random.default_rng(seed)
    centers = np.empty((count, x.shape[1]), dtype=np.float64)
    centers[0] = x[int(rng.integers(len(x)))]
    nearest = np.sum((x - centers[0]) ** 2, axis=1)
    for i in range(1, count):
        total = float(np.sum(nearest))
        probabilities = nearest / total if total > 1e-15 else None
        index = int(rng.choice(len(x), p=probabilities)) if probabilities is not None else i
        centers[i] = x[index]
        nearest = np.minimum(nearest, np.sum((x - centers[i]) ** 2, axis=1))
    for _ in range(iterations):
        distance = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distance, axis=1)
        updated = centers.copy()
        for i in range(count):
            rows = x[labels == i]
            if len(rows):
                updated[i] = np.mean(rows, axis=0)
            else:
                updated[i] = x[int(np.argmax(np.min(distance, axis=1)))]
        if np.max(np.linalg.norm(updated - centers, axis=1)) < 1e-10:
            centers = updated
            break
        centers = updated
    return centers


def widths_from_geometry(centers: np.ndarray, neighbours: int = 8,
                         floor: float = 1e-3) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or len(centers) < 2:
        raise ValueError("at least two centres are required")
    distance = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(distance, np.inf)
    k = min(max(1, int(neighbours)), len(centers) - 1)
    widths = np.median(np.sort(distance, axis=1)[:, :k], axis=1)
    return np.maximum(widths, float(floor))


@dataclass(frozen=True)
class RBFBlock:
    centers: np.ndarray
    widths: np.ndarray

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=np.float64)
        widths = np.asarray(self.widths, dtype=np.float64).reshape(-1)
        if centers.ndim != 2 or len(centers) != len(widths) or not len(centers):
            raise ValueError("invalid RBF block")
        if not np.all(np.isfinite(centers)) or np.any(~np.isfinite(widths)) or np.any(widths <= 0):
            raise ValueError("invalid RBF block values")
        object.__setattr__(self, "centers", centers.copy())
        object.__setattr__(self, "widths", widths.copy())

    def evaluate(self, value: Sequence[float]) -> tuple[np.ndarray, dict[str, float]]:
        z = np.asarray(value, dtype=np.float64).reshape(self.centers.shape[1])
        distance = np.linalg.norm(self.centers - z, axis=1)
        raw = np.exp(-0.5 * (distance / self.widths) ** 2)
        normalized = raw / (1e-12 + float(np.sum(raw)))
        entropy = float(-np.sum(normalized * np.log(np.maximum(normalized, 1e-300))))
        return normalized, {
            "basis_max": float(np.max(normalized)),
            "basis_entropy": entropy,
            "effective_basis_count": float(1.0 / max(np.sum(normalized ** 2), 1e-15)),
            "nearest_center_distance": float(np.min(distance)),
            "basis_l2": float(np.linalg.norm(normalized)),
        }


@dataclass(frozen=True)
class LocalArmResidualConfig:
    normalizers: Mapping[str, FrozenTanhNormalizer]
    blocks: Mapping[str, RBFBlock]
    gamma: Mapping[str, float]
    projection_radius: Mapping[str, float]
    kv: np.ndarray
    kb: np.ndarray
    boundary_layer: np.ndarray
    sigma: float = 1e-3
    dt: float = 1e-3
    tau_abort: np.ndarray | None = None
    virtual_reference_kappa: float = 0.0

    def __post_init__(self) -> None:
        required = ("q", "dq", "qddot", "base_twist", "gravity")
        if set(self.normalizers) != set(required):
            raise ValueError("normalizers must cover q,dq,qddot,base_twist,gravity")
        for key in self.blocks:
            if key not in ("M", "C", "B", "G"):
                raise ValueError(f"unknown RBF block {key}")
        for key in ("M", "C", "B", "G"):
            if key not in self.blocks or key not in self.gamma or key not in self.projection_radius:
                raise ValueError(f"missing block configuration {key}")
            if self.gamma[key] <= 0 or self.projection_radius[key] <= 0:
                raise ValueError("gamma and projection radii must be positive")
        for name, value in (("kv", self.kv), ("kb", self.kb), ("boundary_layer", self.boundary_layer)):
            arr = np.asarray(value, dtype=np.float64).reshape(6)
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"{name} must be positive finite")
            object.__setattr__(self, name, arr.copy())
        if self.tau_abort is None:
            abort = np.full(6, np.inf)
        else:
            abort = np.asarray(self.tau_abort, dtype=np.float64).reshape(6)
            if not np.all(np.isfinite(abort)) or np.any(abort <= 0.0):
                raise ValueError("tau_abort must be positive finite")
        object.__setattr__(self, "tau_abort", abort.copy())
        if self.sigma < 0 or self.dt <= 0:
            raise ValueError("invalid sigma or dt")


class VirtualJointReference:
    """Causal V3 self-motion reference, initialized once without phase resets."""

    def __init__(self, dt: float = 1e-3, *, kappa: float = 0.0) -> None:
        self.dt = float(dt)
        self.kappa = float(kappa)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("virtual reference dt must be positive finite")
        if not np.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError("virtual reference kappa must be nonnegative finite")
        self._qdot_r: np.ndarray | None = None

    @property
    def qdot_r(self) -> np.ndarray | None:
        return None if self._qdot_r is None else self._qdot_r.copy()

    def update(self, measured_dq: Sequence[float], qddot_star: Sequence[float]) -> dict[str, np.ndarray]:
        dq = _finite(measured_dq, (6,), "measured_dq")
        acceleration = _finite(qddot_star, (6,), "qddot_star")
        if self._qdot_r is None:
            self._qdot_r = dq.copy()
        elif self.kappa == 0.0:
            self._qdot_r = self._qdot_r + self.dt * acceleration
        else:
            # Implicit Euler for w_dot = a_q_cmd + kappa * (dq - w).
            # Only the reference state receives this term; qddot_star remains
            # the final acceleration used by nominal inertia and RBF features.
            self._qdot_r = (self._qdot_r + self.dt * acceleration
                            + self.dt * self.kappa * dq) / (1.0 + self.dt * self.kappa)
        return {"qdot_r": self._qdot_r.copy(), "s_E": dq - self._qdot_r,
                "qddot_star": acceleration.copy()}


class LocalArmResidualAdaptationV2:
    """One arm's structured, linear-in-parameters adaptive execution layer."""

    def __init__(self, config: LocalArmResidualConfig) -> None:
        self.config = config
        self.reference = VirtualJointReference(config.dt, kappa=config.virtual_reference_kappa)
        self.weights = {name: np.zeros((self._feature_size(name), 6), dtype=np.float64)
                        for name in ("M", "C", "B", "G")}
        self.projection_count = {name: 0 for name in self.weights}
        self.update_count = 0

    def _feature_size(self, name: str) -> int:
        if name == "M":
            return len(self.config.blocks[name].centers) * 6
        return len(self.config.blocks[name].centers)

    def features(self, q: Sequence[float], dq: Sequence[float], qddot_star: Sequence[float],
                 base_twist: Sequence[float], gravity: Sequence[float]) -> dict[str, Any]:
        qn = self.config.normalizers["q"].transform(_finite(q, (6,), "q"))
        dqn = self.config.normalizers["dq"].transform(_finite(dq, (6,), "dq"))
        an = self.config.normalizers["qddot"].transform(_finite(qddot_star, (6,), "qddot_star"))
        bn = self.config.normalizers["base_twist"].transform(_finite(base_twist, (6,), "base_twist"))
        gn = self.config.normalizers["gravity"].transform(_finite(gravity, (3,), "gravity"))
        phi_m, dm = self.config.blocks["M"].evaluate(qn)
        phi_c, dc = self.config.blocks["C"].evaluate(np.r_[qn, dqn])
        phi_b, db = self.config.blocks["B"].evaluate(np.r_[qn, bn])
        phi_g, dg = self.config.blocks["G"].evaluate(np.r_[qn, gn])
        # vec(phi_M * qddot) preserves Delta M(q) qddot* while remaining linear.
        psi_m = np.kron(phi_m, an)
        psi = np.r_[psi_m, phi_c, phi_b, phi_g]
        return {"psi": psi, "blocks": {"M": psi_m, "C": phi_c, "B": phi_b, "G": phi_g},
                "normalized": {"q": qn, "dq": dqn, "qddot": an, "base_twist": bn, "gravity": gn},
                "basis": {"M": dm, "C": dc, "B": db, "G": dg}}

    def _prediction(self, feature: Mapping[str, Any]) -> np.ndarray:
        return sum(self.weights[name].T @ feature["blocks"][name] for name in ("M", "C", "B", "G"))

    def propose(self, *, q: Sequence[float], dq: Sequence[float], qddot_star: Sequence[float],
                base_twist: Sequence[float], gravity: Sequence[float]) -> dict[str, Any]:
        reference = self.reference.update(dq, qddot_star)
        feature = self.features(q, dq, qddot_star, base_twist, gravity)
        estimate = self._prediction(feature)
        s = reference["s_E"]
        robust = -self.config.kb * np.tanh(s / self.config.boundary_layer)
        damping = -self.config.kv * s
        correction = estimate + damping + robust
        if not np.all(np.isfinite(correction)):
            raise RuntimeError("nonfinite local residual correction")
        if np.any(np.abs(correction) > self.config.tau_abort):
            raise AdaptiveAbortError("local residual correction exceeded abort torque budget")
        return {**reference, **feature, "delta_hat": estimate.copy(), "tau_Ks": damping.copy(),
                "tau_B": robust.copy(),
                "tau_E": correction.copy(), "weight_norms": self.weight_norms()}

    def update(self, feature: Mapping[str, Any], s_E: Sequence[float], gate: bool) -> dict[str, Any]:
        s = _finite(s_E, (6,), "s_E")
        derivatives: dict[str, np.ndarray] = {}
        adaptation_norms: dict[str, float] = {}
        leakage_norms: dict[str, float] = {}
        derivative_norms: dict[str, float] = {}
        boundary_proximity: dict[str, float] = {}
        projection_active: dict[str, bool] = {}
        for name in ("M", "C", "B", "G"):
            psi = np.asarray(feature["blocks"][name], dtype=np.float64)
            gamma = float(self.config.gamma[name])
            adaptation = -gamma * np.outer(psi, s)
            leakage = -self.config.sigma * gamma * self.weights[name]
            raw = adaptation + leakage
            # The execution gate is a hard update gate: closed means exactly
            # zero derivative and the weights are retained without reset.
            old = self.weights[name]
            norm = float(np.linalg.norm(old))
            radius = float(self.config.projection_radius[name])
            projected = raw.copy() if gate else np.zeros_like(raw)
            active = False
            if gate and norm >= radius * (1.0 - 1e-12):
                outward = float(np.sum(old * projected))
                if outward > 0.0:
                    projected -= (outward / max(norm * norm, 1e-30)) * old
                    active = True
            candidate = old + self.config.dt * projected
            candidate_norm = float(np.linalg.norm(candidate))
            if gate and candidate_norm > radius:
                candidate *= radius / candidate_norm
                active = True
            if active:
                self.projection_count[name] += 1
            derivative = (candidate - old) / self.config.dt if gate else np.zeros_like(old)
            self.weights[name] = candidate
            derivatives[name] = derivative
            adaptation_norms[name] = float(np.linalg.norm(adaptation)) if gate else 0.0
            leakage_norms[name] = float(np.linalg.norm(leakage)) if gate else 0.0
            derivative_norms[name] = float(np.linalg.norm(derivative))
            boundary_proximity[name] = float(np.linalg.norm(candidate) / radius)
            projection_active[name] = active
        self.update_count += 1
        return {"gate": bool(gate), "derivatives": derivatives, "weight_norms": self.weight_norms(),
                "adaptation_norms": adaptation_norms, "leakage_norms": leakage_norms,
                "derivative_norms": derivative_norms,
                "boundary_proximity": boundary_proximity,
                "projection_active": projection_active}

    def weight_norms(self) -> dict[str, float]:
        return {name: float(np.linalg.norm(value)) for name, value in self.weights.items()}




class RBFV3Controller(ReachBandlimitedSelfInertiaV3):
    """Frozen V3 common/object controller used by the RBF-V3 execution demo."""


class RBFV3LocalArm(LocalArmResidualAdaptationV2):
    """Structured local RBF prediction, damping, robust torque and adaptation."""


__all__ += ["FrozenTanhNormalizer", "RBFBlock", "LocalArmResidualConfig",
            "VirtualJointReference", "RBFV3Controller", "RBFV3LocalArm"]
