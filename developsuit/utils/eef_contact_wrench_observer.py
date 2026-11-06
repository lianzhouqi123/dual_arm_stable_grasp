"""Wrist F/T to equivalent EEF contact-wrench observation.

The control-path observer in this module deliberately has no access to MuJoCo
constraint-force arrays.  It uses only wrist sensing, calibrated inertial
parameters, and body kinematic/dynamic state.

Wrenches are world-frame ``[Fx, Fy, Fz, Tx, Ty, Tz]`` and describe the force
exerted by the distal gripper subtree on its environment.  Every moment is
reported about the configured EEF reference point.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np


@dataclass(frozen=True)
class LocalMeasurementPacket:
    """One arm's causal measurement snapshot consumed by the formal observer.

    The packet is deliberately arm-local.  ``body_*`` arrays contain only the
    selected distal subtree and are expressed in the world frame at the
    completed physical-sample timestamp.  In this simulator they are sourced
    by the explicit ``LOCAL_ACCELERATION_SENSOR_PROXY`` adapter; hardware
    deployment would require equivalent local IMU/rigid-body acceleration
    channels.  No MuJoCo model/data object is retained in this interface.
    """

    arm: int
    timestamp: float
    sensor_wrench: np.ndarray
    sensor_position_world: np.ndarray
    sensor_rotation_world: np.ndarray
    eef_position_world: np.ndarray
    eef_rotation_world: np.ndarray
    weld_torque_scale: float
    body_ids: np.ndarray
    body_positions_world: np.ndarray
    body_rotations_world: np.ndarray
    body_velocities_world: np.ndarray
    body_accelerations_world: np.ndarray
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    joint_acceleration_causal: np.ndarray
    base_pose_world: np.ndarray
    base_twist_world: np.ndarray
    base_acceleration_causal: np.ndarray
    local_joint_position: np.ndarray
    local_joint_velocity: np.ndarray
    sample_available_time: float
    acceleration_source: str = "LOCAL_ACCELERATION_SENSOR_PROXY"

    def __post_init__(self) -> None:
        arrays = {
            "sensor_wrench": (6,), "sensor_position_world": (3,),
            "sensor_rotation_world": (3, 3), "eef_position_world": (3,),
            "eef_rotation_world": (3, 3),
            "body_ids": (len(np.asarray(self.body_ids).reshape(-1)),),
            "body_positions_world": (len(np.asarray(self.body_ids).reshape(-1)), 3),
            "body_rotations_world": (len(np.asarray(self.body_ids).reshape(-1)), 3, 3),
            "body_velocities_world": (len(np.asarray(self.body_ids).reshape(-1)), 6),
            "body_accelerations_world": (len(np.asarray(self.body_ids).reshape(-1)), 6),
            "joint_position": (6,), "joint_velocity": (6,),
            "joint_acceleration_causal": (6,), "base_pose_world": (7,),
            "base_twist_world": (6,), "base_acceleration_causal": (6,),
        }
        arrays["local_joint_position"] = np.asarray(self.local_joint_position).shape
        arrays["local_joint_velocity"] = arrays["local_joint_position"]
        for name, shape in arrays.items():
            value = np.asarray(getattr(self, name), dtype=np.int64 if name == "body_ids" else np.float64)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite with shape {shape}, got {value.shape}")
            value = value.copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.arm not in (0, 1) or int(self.arm) != self.arm or not np.isfinite(float(self.timestamp)):
            raise ValueError("invalid local packet arm or timestamp")
        object.__setattr__(self, "arm", int(self.arm))
        if (not np.isfinite(float(self.sample_available_time))
                or self.sample_available_time + 1e-9 < self.timestamp):
            raise ValueError("measurement cannot be available before its sample timestamp")
        if not np.isfinite(float(self.weld_torque_scale)):
            raise ValueError("weld_torque_scale must be finite")
        if self.acceleration_source not in {
            "LOCAL_ACCELERATION_SENSOR_PROXY", "LOCAL_CAUSAL_KINEMATICS"
        }:
            raise ValueError("unknown local acceleration source")


@dataclass(frozen=True)
class LocalNominalInertia:
    """Immutable static inertias for exactly one arm's distal subtree."""
    arm: int
    body_ids: tuple[int, ...]
    mass: tuple[float, ...]
    principal_inertia: tuple[tuple[float, float, float], ...]


def _quaternion_product(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Hamilton product for MuJoCo-order ``[w, x, y, z]`` quaternions."""
    w1, x1, y1, z1 = np.asarray(first, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(second, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def site_weld_torque_multiplier_to_physical_map_world(
    robot_site_rotation_world: Sequence[Sequence[float]],
    object_site_rotation_world: Sequence[Sequence[float]],
    torque_scale: float,
) -> np.ndarray:
    """Return the map from MuJoCo site-weld sensor torque to physical torque.

    MuJoCo's site-weld rotational constraint is parameterized by the vector
    part of a relative quaternion.  Its rotational Jacobian is therefore
    ``B * (omega_robot - omega_object)``, where ``B`` contains the quaternion
    derivative and the weld ``torquescale``.  ``mj_rnePostConstraint`` places
    the three raw equality multipliers in ``cfrc_int`` as though they were a
    world torque; consequently a force/torque sensor outside that weld reports
    the multiplier coordinates, not ``J_rot.T @ multiplier``.

    This project-specific calibration recovers the physical torque exerted by
    the gripper on the payload without reading the equality multiplier or any
    constraint-force array.  The returned map is intended only while the
    site-based grasp weld is active.  Force channels are unaffected.
    """
    robot_rotation = np.asarray(
        robot_site_rotation_world, dtype=np.float64
    ).reshape(3, 3)
    object_rotation = np.asarray(
        object_site_rotation_world, dtype=np.float64
    ).reshape(3, 3)

    relative_rotation = object_rotation.T @ robot_rotation
    relative_quaternion = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(relative_quaternion, relative_rotation.reshape(9))
    # The active grasp weld remains close to identity.  Canonicalizing removes
    # the otherwise arbitrary matrix-to-quaternion sign without changing its
    # represented orientation.
    if relative_quaternion[0] < 0.0:
        relative_quaternion *= -1.0

    quaternion_jacobian = np.empty((3, 3), dtype=np.float64)
    for world_axis in range(3):
        # R_object.T maps a world angular-velocity axis into site-2 axes.
        axis_in_object_site = object_rotation[world_axis, :]
        axis_quaternion = np.concatenate(([0.0], axis_in_object_site))
        quaternion_jacobian[:, world_axis] = (
            0.5
            * float(torque_scale)
            * _quaternion_product(axis_quaternion, relative_quaternion)[1:]
        )

    # The wrist observer reports gripper-on-payload action, whereas the raw
    # sensor multiplier appears with the opposite action sign.
    return -quaternion_jacobian.T


def transport_wrench_world(
    wrench_world: Sequence[float],
    from_point_world: Sequence[float],
    to_point_world: Sequence[float],
) -> np.ndarray:
    """Transport a world-frame wrench between reference points."""
    wrench = np.asarray(wrench_world, dtype=np.float64).reshape(6)
    from_point = np.asarray(from_point_world, dtype=np.float64).reshape(3)
    to_point = np.asarray(to_point_world, dtype=np.float64).reshape(3)
    force = wrench[:3]
    return np.concatenate(
        (force, wrench[3:] + np.cross(from_point - to_point, force))
    )


def rotate_wrench_to_world(
    wrench_local: Sequence[float], rotation_world_from_local: Sequence[Sequence[float]]
) -> np.ndarray:
    """Rotate force and moment without changing their reference point."""
    wrench = np.asarray(wrench_local, dtype=np.float64).reshape(6)
    rotation = np.asarray(
        rotation_world_from_local, dtype=np.float64
    ).reshape(3, 3)
    return np.concatenate((rotation @ wrench[:3], rotation @ wrench[3:]))


def rigid_body_inertial_wrench_at_reference_world(
    *,
    mass: float,
    inertia_world: Sequence[Sequence[float]],
    com_position_world: Sequence[float],
    angular_velocity_world: Sequence[float],
    spatial_acceleration_at_com_world: Sequence[float],
    reference_point_world: Sequence[float],
) -> np.ndarray:
    """Return one body's Newton–Euler inertial wrench at a reference point.

    ``spatial_acceleration_at_com_world`` is ``[alpha, a_com]``.  MuJoCo's
    ``mj_objectAcceleration(..., mjOBJ_BODY, ..., flg_local=0)`` already has
    exactly this reference point and orientation.  Its linear component also
    follows MuJoCo's proper-acceleration convention and therefore includes the
    gravity base acceleration needed for a wrist-load prediction.
    """
    inertia = np.asarray(inertia_world, dtype=np.float64).reshape(3, 3)
    com_position = np.asarray(com_position_world, dtype=np.float64).reshape(3)
    omega = np.asarray(angular_velocity_world, dtype=np.float64).reshape(3)
    acceleration = np.asarray(
        spatial_acceleration_at_com_world, dtype=np.float64
    ).reshape(6)
    reference = np.asarray(reference_point_world, dtype=np.float64).reshape(3)

    force = float(mass) * acceleration[3:]
    torque_at_com = (
        inertia @ acceleration[:3]
        + np.cross(omega, inertia @ omega)
    )
    torque_at_reference = (
        torque_at_com + np.cross(com_position - reference, force)
    )
    return np.concatenate((force, torque_at_reference))


def distal_subtree_dynamics_wrench_at_eef_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_ids: Sequence[int],
    eef_position_world: Sequence[float],
) -> np.ndarray:
    """Sum the complete calibrated distal-subtree inertial wrench at the EEF."""
    eef_position = np.asarray(eef_position_world, dtype=np.float64).reshape(3)
    result = np.zeros(6, dtype=np.float64)
    for body_id_value in body_ids:
        body_id = int(body_id_value)
        mass = float(model.body_mass[body_id])
        if mass <= 0.0:
            continue

        # For mjOBJ_BODY these are centered at xipos, not xpos.  Do not add a
        # second body-origin-to-COM acceleration transport here.
        velocity_at_com = np.zeros(6, dtype=np.float64)
        acceleration_at_com = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
            velocity_at_com,
            0,
        )
        mujoco.mj_objectAcceleration(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
            acceleration_at_com,
            0,
        )
        inertia_rotation = data.ximat[body_id].reshape(3, 3)
        inertia_world = (
            inertia_rotation
            @ np.diag(model.body_inertia[body_id])
            @ inertia_rotation.T
        )
        result += rigid_body_inertial_wrench_at_reference_world(
            mass=mass,
            inertia_world=inertia_world,
            com_position_world=data.xipos[body_id],
            angular_velocity_world=velocity_at_com[:3],
            spatial_acceleration_at_com_world=acceleration_at_com,
            reference_point_world=eef_position,
        )
    return result


def distal_subtree_dynamics_wrench_from_measurement(
    model: mujoco.MjModel | LocalNominalInertia,
    packet: LocalMeasurementPacket,
) -> np.ndarray:
    """Compute the same complete distal wrench from one local packet.

    ``model`` supplies only frozen nominal masses and principal inertias.  All
    kinematic velocities/accelerations come from ``packet``; this function does
    not call MuJoCo forward dynamics or read any constraint-force array.
    """
    result = np.zeros(6, dtype=np.float64)
    for index, body_id_value in enumerate(packet.body_ids):
        body_id = int(body_id_value)
        mass = float(model.mass[index] if isinstance(model, LocalNominalInertia) else model.body_mass[body_id])
        if mass <= 0.0:
            continue
        rotation = packet.body_rotations_world[index]
        diagonal = model.principal_inertia[index] if isinstance(model, LocalNominalInertia) else model.body_inertia[body_id]
        inertia_world = rotation @ np.diag(diagonal) @ rotation.T
        result += rigid_body_inertial_wrench_at_reference_world(
            mass=mass,
            inertia_world=inertia_world,
            com_position_world=packet.body_positions_world[index],
            angular_velocity_world=packet.body_velocities_world[index, :3],
            spatial_acceleration_at_com_world=packet.body_accelerations_world[index],
            reference_point_world=packet.eef_position_world,
        )
    return result


def estimate_eef_contact_wrench_world(
    *,
    raw_sensor_wrench: Sequence[float],
    sensor_rotation_world: Sequence[Sequence[float]],
    sensor_position_world: Sequence[float],
    eef_position_world: Sequence[float],
    distal_dynamics_wrench_at_eef_world: Sequence[float],
    contact_torque_map_world: Optional[Sequence[Sequence[float]]] = None,
) -> np.ndarray:
    """Observe the equivalent grasp-contact wrench at the EEF.

    The subtraction sign matches MuJoCo's wrist-sensor convention: the sensor
    cut contains distal inertial/gravity load plus the wrench exerted by the
    gripper on its environment.  Static no-contact tests and equality-weld
    validation independently enforce this convention.
    """
    at_sensor_world = rotate_wrench_to_world(
        raw_sensor_wrench, sensor_rotation_world
    )
    at_eef_world = transport_wrench_world(
        at_sensor_world, sensor_position_world, eef_position_world
    )
    distal = np.asarray(
        distal_dynamics_wrench_at_eef_world, dtype=np.float64
    ).reshape(6)
    contact = at_eef_world - distal
    if contact_torque_map_world is not None:
        torque_map = np.asarray(
            contact_torque_map_world, dtype=np.float64
        ).reshape(3, 3)
        contact[3:] = torque_map @ contact[3:]
    return contact
