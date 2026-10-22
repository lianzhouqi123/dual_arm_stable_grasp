"""仅在当前控制 tick 内、四组显式输入逐字节相同才命中的动力学缓存。"""
import numpy as np


class TickArmDynamicsCache:
    def __init__(self, backend):
        self.backend = backend
        self.values = {}
        self.hits = self.misses = 0

    def begin_tick(self):
        self.values.clear()

    def evaluate(self, base_pose_world, base_twist_world, q_arm, dq_arm):
        inputs = (base_pose_world, base_twist_world, q_arm, dq_arm)
        key = tuple(np.asarray(x, dtype=np.float64).tobytes() for x in inputs)
        if key in self.values:
            self.hits += 1
            return self.values[key]
        self.misses += 1
        # 调用原类方法，不改变冻结后端；返回字段都由原函数生成。
        result = type(self.backend).evaluate(self.backend, *inputs)
        self.values[key] = result
        return result
