"""固定三维 float64 数值特化；原函数代码、控制分支和运算顺序不变。

只为快速控制器建立私有函数全局命名空间，不修改 NumPy 或冻结模块。
因此原审计模式以及其他实验仍使用原函数。非目标形状/类型回退 NumPy。
"""
from types import FunctionType
import numpy as np

from developsuit.controllers import rbf_v3 as primary
from developsuit.utils import eef_contact_wrench_observer as observer
from developsuit.runtime.local_fullband_runtime import (
    frozen, _nominal_eef_references, compose_eef_references,
)
from developsuit.controllers.local_admittance_primitives import compose_local


def cross3(a, b, *args, **kwargs):
    if (args or kwargs or not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray)
            or a.shape != (3,) or b.shape != (3,) or a.dtype != np.float64 or b.dtype != np.float64):
        return np.cross(a, b, *args, **kwargs)
    # 与 np.cross 的三个 multiply/subtract 分量顺序一致；没有 FMA/fastmath。
    return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])


class _NumpyWithCross3:
    cross = staticmethod(cross3)

    def __getattr__(self, name):
        return getattr(np, name)


def _specialize(function, **overrides):
    namespace = dict(function.__globals__, np=_NumpyWithCross3(), **overrides)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__doc__ = function.__doc__
    return result


_inertial = _specialize(observer.rigid_body_inertial_wrench_at_reference_world)
_distal = _specialize(observer.distal_subtree_dynamics_wrench_at_eef_world,
                      rigid_body_inertial_wrench_at_reference_world=_inertial)
_transport = _specialize(observer.transport_wrench_world)
_contact = _specialize(observer.estimate_eef_contact_wrench_world,
                       transport_wrench_world=_transport)


class FixedShapeWrenchEstimator(frozen.NominalWrenchEstimator):
    # 只换局部三维乘减实现；两个 Observer 仍分别 forward，各自消费原相位传感器。
    estimate = _specialize(frozen.NominalWrenchEstimator.estimate,
        distal_subtree_dynamics_wrench_at_eef_world=_distal,
        estimate_eef_contact_wrench_world=_contact)


_kinematics = _specialize(primary.common_kinematics)
_object_command = _specialize(primary.object_inertia_command, common_kinematics=_kinematics)
_desired_acceleration = _specialize(primary.desired_common_acceleration)
_grasp_acceleration = _specialize(primary.rigid_grasp_acceleration)


class FixedShapePrimary(primary.RBFV3Controller):
    desired_common_twist = staticmethod(_specialize(primary.DeployableCommonPD.desired_common_twist))
    local = _specialize(primary.ReachBandlimitedSelfInertiaV3.local,
        desired_common_acceleration=_desired_acceleration,
        object_inertia_command=_object_command,
        rigid_grasp_acceleration=_grasp_acceleration)


nominal_reference = _specialize(_nominal_eef_references)
zero_reference = _specialize(compose_eef_references)
local_reference = _specialize(compose_local)
