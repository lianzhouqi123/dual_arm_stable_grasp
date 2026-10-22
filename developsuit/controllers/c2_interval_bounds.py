"""五次 C2 轨迹的保守连续区间包络；不能证明时交给原极值求根器。

幂基多项式转为 Bernstein 基后，整个 [0, 1] 区间的取值位于控制系数
的凸包内。位置为五次，速度为四次；常数、退化和重根不需要特殊求根。
这里仅提供“严格在边界内”的充分证明，不用包络越界代替原拒绝判定。
"""
from math import comb
import numpy as np


def _conversion(degree):
    return np.asarray([[comb(i, k)/comb(degree, k) if k <= i else 0.
                        for k in range(degree+1)] for i in range(degree+1)])


_POSITION = _conversion(5)
_VELOCITY = _conversion(4)
_DERIVATIVE = np.arange(1., 6.)[:, None]
_ROUNDING = 256*np.finfo(float).eps
_TINY = np.finfo(float).tiny
for _matrix in (_POSITION, _VELOCITY, _DERIVATIVE):
    _matrix.setflags(write=False)


def certifies_position_velocity(coefficients, duration, displacement_limit, velocity_limit):
    """包络加上向外的舍入裕量后，是否仍严格满足原 p/v 边界。

    系数必须是归一化区间时间 s 的升幂序；duration 是物理秒数。
    对幅值过大、非有限、零时长或临界值返回 False，由原求根器裁决。
    256 eps 的误差裕量覆盖此小规模基变换/导数/求和的浮点舍入；
    微小及下溢系数另加 tiny，避免把数值不确定性当作安全证明。
    """
    c = np.asarray(coefficients)
    if c.shape != (6, 6) or c.dtype != np.float64 or not np.isfinite(c).all() or not np.isfinite(duration) or duration <= 0:
        return False
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        derivative = _DERIVATIVE*c[1:]/duration
        bp, bv = _POSITION@c, _VELOCITY@derivative
        pe = _ROUNDING*np.sum(abs(c), axis=0)+_TINY
        ve = _ROUNDING*np.sum(abs(derivative), axis=0)+_TINY
        pbound = np.max(abs(bp), axis=0)+pe
        vbound = np.max(abs(bv), axis=0)+ve
    return bool(np.all(pbound < displacement_limit) and np.all(vbound < velocity_limit))
