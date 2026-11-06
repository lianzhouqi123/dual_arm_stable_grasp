"""全频带本地柔顺控制运行态；仅初始化实际使用的控制、通信和记录状态。"""
from __future__ import annotations
from typing import Any
import numpy as np
from developsuit.runtime import local_fullband_plant as frozen
from developsuit.controllers.common_centered_eef_admittance_v1 import (
    CommonCenteredBasis, compose_eef_references, execute_incremental_arm_reference,
)
ROOT = frozen.ROOT

def _nominal_eef_references(desired_pose: np.ndarray, desired_twist: np.ndarray,
                            desired_acceleration: np.ndarray, grasps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    poses = frozen._eef_desired_poses(desired_pose, grasps)
    rotation = frozen.quat2mat(desired_pose[3:])
    velocity = np.empty((2, 6))
    acceleration = np.empty((2, 6))
    for arm, grasp in enumerate(grasps):
        radius = rotation @ grasp[:3]
        omega = desired_twist[3:]
        alpha = desired_acceleration[3:]
        velocity[arm] = np.r_[desired_twist[:3] + np.cross(omega, radius), omega]
        acceleration[arm] = np.r_[desired_acceleration[:3] + np.cross(alpha, radius)
                                  + np.cross(omega, np.cross(omega, radius)), alpha]
    return poses, velocity, acceleration


class ExperimentRuntime:
    """从本次预抓取末态创建；由快速或参考控制器接管，无历史状态加载。"""
    def __init__(self, setup: dict[str, Any], schedule: dict[str, np.ndarray],
                 calibration: dict[str, Any], rbf_config: dict[str, Any],
                 previous_tau: np.ndarray):
        self.setup, self.schedule, self.calibration = setup, schedule, calibration
        self.model, self.data = setup["model"], setup["data"]
        self.controller = frozen._v3_controller()
        self.bias = frozen.NominalArmBiasProvider(frozen.XML_DEFAULT, self.model)
        self.estimator = frozen.NominalPayloadGraspEstimator(
            calibration["mass"], calibration["com"], calibration["grasps"])
        source_env = setup.get("existing_env")
        self.measurement_adapter = getattr(source_env, "local_measurement_adapter", None)
        from developsuit.p4_s3b.observer import (
            GraspRotationMeasurementAdapter,
            LocalGraspCalibratedWrenchEstimator,
        )
        nominal_xml = ROOT / frozen.RELATIVE_ESTIMATOR_MODEL_SOURCE
        if not isinstance(self.measurement_adapter, GraspRotationMeasurementAdapter):
            self.measurement_adapter = GraspRotationMeasurementAdapter(nominal_xml)
        self.wrench_estimator = LocalGraspCalibratedWrenchEstimator(nominal_xml)
        if self.wrench_estimator.model_hash != setup["nominal_plant_hash"]:
            raise RuntimeError("nominal wrench estimator hash mismatch")
        self.smoothers = [frozen.CausalEEFPacketSmoother(frozen.COMM_SMOOTH_TICKS)
                          for _ in range(2)]
        self.packets = [None, None]
        self.locals = frozen._phase_b_controllers(rbf_config)
        self.previous = np.asarray(previous_tau).copy()
        self.basis = CommonCenteredBasis.from_grasp_points(
            np.asarray(calibration["grasps"])[:, :3], np.asarray(calibration["com"]))
        self.shared_rotation: np.ndarray | None = None
        self.offset = 0
        self.safety = {"finite": True, "weld": True, "solver_warning": False,
                       "actuator_saturation": False, "torque_saturation": False,
                       "offset_exceeded": False, "velocity_exceeded": False}

