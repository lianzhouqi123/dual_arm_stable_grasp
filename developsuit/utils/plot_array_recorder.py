"""只记录当前仿真绘图字段：预分配数组，结束时一次保存，无循环压缩暂停。"""
from pathlib import Path
import numpy as np


class PlotArrayRecorder:
    def __init__(self, output, capacity, *, postprocess=None, save_timeseries=True):
        self.output = Path(output)
        self.capacity = int(capacity)
        self.postprocess, self.save_timeseries = postprocess, save_timeseries
        self.count, self.arrays, self.result = 0, {}, None

    def append(self, row):
        if self.result is not None:
            raise RuntimeError('已结束的数据记录器不能继续追加')
        if self.count >= self.capacity:
            raise RuntimeError('绘图记录超过本次任务容量')
        if not self.arrays:
            for key, value in row.items():
                a = np.asarray(value)
                if a.dtype.hasobject:
                    raise ValueError('绘图字段不允许对象数组')
                self.arrays[key] = np.empty((self.capacity,)+a.shape, dtype=a.dtype)
        if row.keys() != self.arrays.keys():
            raise ValueError('绘图字段集合发生改变')
        for key, value in row.items():
            self.arrays[key][self.count] = value
        self.count += 1

    def combine(self):
        if self.result is not None:
            return self.result
        result = {key: value[:self.count] for key, value in self.arrays.items()} if self.count else {}
        if self.postprocess is not None:
            result = self.postprocess(result)
        if result and self.save_timeseries:
            np.savez_compressed(self.output/'closed_loop_timeseries.npz', **result)
        self.result = result
        return result
