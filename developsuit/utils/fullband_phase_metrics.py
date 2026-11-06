"""全频带demo的阶段评价；只消费本次记录，绝不参与控制或混合力/力矩单位。"""
from pathlib import Path
import numpy as np


def calculate_phase_metrics(arrays, schedule, phase_names, dt, *,
                            phases=('circle', 'disturbance'), takeover_phase='weld_hold'):
    """等步长矩形积分：sqrt(sum(||e_k||²)*dt/(N*dt))。

    通过global_index映射真实schedule.phase_id；不直接用浮点time截取。
    object_error沿用Primary/原评价的log(R_d R_o^T)短弧旋转向量。
    F_I_phys是正式12D Physical Internal投影，前后每6维各一臂，
    作用点为各EEF、使用物体坐标轴；不减预载、不代入hf_residual。
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('评价采样周期必须为有限正数')
    if len(set(phase_names)) != len(phase_names):
        raise ValueError('任务阶段名称不能重复')
    requested = (*phases, takeover_phase)
    if any(name not in phase_names for name in requested):
        raise ValueError('评价阶段必须属于任务阶段')
    result = dict(dt_s=float(dt), integration='uniform rectangular: sqrt(sum(norm_squared)*dt/(N*dt))',
        orientation_definition='object_error[3:6]: shortest-arc rotation vector log(R_d @ R_o.T)',
        internal_source='F_I_phys = P_I @ F_contact; object axes, moment at each EEF; preload retained',
        phases={}, takeover_peaks=None)
    if schedule is None:
        result['phases'] = {name: dict(status='unavailable', reason='任务尚未生成', samples=0) for name in phases}
        result['takeover_peaks'] = dict(phase=takeover_phase, status='unavailable', reason='任务尚未生成', samples=0)
        return result
    scheduled = np.asarray(schedule['phase_id'])
    if scheduled.ndim != 1 or scheduled.dtype.kind not in 'iu' or np.any((scheduled < 0) | (scheduled >= len(phase_names))):
        raise ValueError('任务phase_id必须是一维合法整数数组')
    indices = np.asarray(arrays['global_index']) if arrays else np.empty(0, dtype=int)
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or np.any((indices < 0) | (indices >= len(scheduled))):
        raise ValueError('global_index必须对应合法任务索引')
    if len(indices) > 1 and np.any(np.diff(indices) != 1):
        raise ValueError('阶段RMS要求连续1kHz样本，不接受缺帧或重复样本')
    n = len(indices)
    times = np.asarray(arrays['time'], float) if n else np.empty(0)
    errors = np.asarray(arrays['object_error'], float) if n else np.empty((0, 6))
    internal = np.asarray(arrays['F_I_phys'], float) if n else np.empty((0, 12))
    if times.shape != (n,) or errors.shape != (n, 6) or internal.shape not in ((n, 12), (n, 2, 6)):
        raise ValueError('time/object_error/F_I_phys时序形状不匹配')
    if not np.isfinite(times).all() or (n > 1 and not np.allclose(np.diff(times), dt, rtol=0, atol=1e-9)):
        raise ValueError('阶段RMS要求有限、等间隔的1kHz采样时刻')
    internal = internal.reshape(n, 2, 6)
    actual_phase = scheduled[indices]

    def evaluate(name, peaks_only=False):
        phase_id = phase_names.index(name)
        expected = np.flatnonzero(scheduled == phase_id)
        mask = actual_phase == phase_id
        observed = indices[mask]
        entry = dict(phase=name, samples=int(mask.sum()), expected_samples=len(expected),
            scheduled_start_s=float(expected[0]*dt) if len(expected) else None,
            scheduled_end_s=float((expected[-1]+1)*dt) if len(expected) else None,
            status='complete' if len(expected) and np.array_equal(observed, expected) else 'partial' if len(observed) else 'unavailable',
            duration_s=float(mask.sum()*dt),
            observed_first_time_s=float(times[mask][0]) if mask.any() else None,
            observed_last_time_s=float(times[mask][-1]) if mask.any() else None)
        if not mask.any():
            entry['reason'] = '本次没有该阶段样本；不以0代替缺失指标'
            return entry
        error = errors[mask]
        fi = internal[mask]
        if not np.isfinite(error).all() or not np.isfinite(fi).all():
            entry.update(status='invalid', reason='该阶段存在非有限误差或Internal；未删除异常样本')
            return entry
        p2 = np.sum(error[:, :3]**2, axis=1)
        r2 = np.sum(error[:, 3:]**2, axis=1)
        entry.update(payload_position_max_m=float(np.sqrt(p2.max())),
                     payload_orientation_max_rad=float(np.sqrt(r2.max())))
        entry['payload_position_max_mm'] = 1000*entry['payload_position_max_m']
        entry['payload_orientation_max_deg'] = float(np.rad2deg(entry['payload_orientation_max_rad']))
        if not peaks_only:
            entry.update(payload_position_rms_m=float(np.sqrt(p2.mean())),
                         payload_orientation_rms_rad=float(np.sqrt(r2.mean())),
                         arms=[dict(arm=i+1,
                             internal_force_rms_N=float(np.sqrt(np.mean(np.sum(fi[:, i, :3]**2, axis=1)))),
                             internal_moment_rms_Nm=float(np.sqrt(np.mean(np.sum(fi[:, i, 3:]**2, axis=1)))))
                             for i in range(2)])
            entry['payload_position_rms_mm'] = 1000*entry['payload_position_rms_m']
            entry['payload_orientation_rms_deg'] = float(np.rad2deg(entry['payload_orientation_rms_rad']))
        return entry

    result['phases'] = {name: evaluate(name) for name in phases}
    result['takeover_peaks'] = evaluate(takeover_phase, peaks_only=True)
    return result


def format_phase_metrics_markdown(metrics, run_name, completed):
    status = metrics.get('run_description', '完整36秒') if completed else '提前停止，仅评价本次已有样本'
    lines = [f'# 分阶段跟踪与Physical Internal评价：{run_name}', '',
             f"运行状态：{status}。", '',
             'RMS采用1kHz等步长矩形积分：sqrt(Σ||向量||²·dt / (N·dt))，T=N·dt；不对三个轴再取平均。',
             '样本由global_index对应的真实任务phase_id选取；下列区间为物理输入时刻的左闭右开区间。',
             '姿态沿用原object_error：e_R=log(R_d R_oᵀ)的短弧SO(3)旋转向量，不是欧拉角之差。',
             'Internal使用正式F_I_phys=P_I F_contact，每臂在自身EEF作用点、使用物体坐标轴，包含必要预载；Force与Moment分别统计，不合并单位，不使用本地残差。', '']
    labels = {'complete': '完整', 'partial': '部分', 'unavailable': '未覆盖', 'invalid': '无效'}
    for name, entry in metrics['phases'].items():
        lines += [f'## {name}', '']
        if entry.get('scheduled_start_s') is not None:
            lines += [f"计划窗口：[{entry['scheduled_start_s']:.3f}, {entry['scheduled_end_s']:.3f}) s；"
                      f"实际{entry['samples']}/{entry['expected_samples']}个样本，T={entry['duration_s']:.3f}s；"
                      f"状态：{labels[entry['status']]}。", '']
        if 'payload_position_rms_m' not in entry:
            lines += [f"指标：N/A（{entry.get('reason', '无数据')}）。", '']
            continue
        lines += ['| 指标 | 数值 |', '|---|---:|',
                  f"| 载荷位置RMS E_p | {entry['payload_position_rms_mm']:.6f} mm（{entry['payload_position_rms_m']:.9g} m） |",
                  f"| 载荷姿态RMS E_R | {entry['payload_orientation_rms_deg']:.6f} deg（{entry['payload_orientation_rms_rad']:.9g} rad） |",
                  f"| 载荷最大位置误差 | {entry['payload_position_max_mm']:.6f} mm |",
                  f"| 载荷最大姿态误差 | {entry['payload_orientation_max_deg']:.6f} deg |", '']
        lines += ['| 机械臂 | Internal Force RMS / N | Internal Moment RMS / N·m |', '|---|---:|---:|']
        for arm in entry['arms']:
            lines += [f"| arm{arm['arm']} | {arm['internal_force_rms_N']:.9g} | {arm['internal_moment_rms_Nm']:.9g} |"]
        lines += ['']
    entry = metrics['takeover_peaks']
    lines += [f"## 抓持接管阶段峰值（{entry['phase']}，单独报告）", '']
    if entry.get('scheduled_start_s') is not None:
        lines += [f"窗口：[{entry['scheduled_start_s']:.3f}, {entry['scheduled_end_s']:.3f}) s；"
                  f"实际{entry['samples']}/{entry['expected_samples']}个样本；状态：{labels[entry['status']]}。", '']
    if 'payload_position_max_m' in entry:
        lines += [f"最大位置误差：{entry['payload_position_max_mm']:.6f} mm。",
                  f"最大姿态误差：{entry['payload_orientation_max_deg']:.6f} deg。", '']
    else:
        lines += [f"峰值：N/A（{entry.get('reason', '无数据')}）。", '']
    lines += ['焊接前的预抓取样本不进入这些跟踪或Internal指标；接管峰值不并入circle/disturbance RMS。', '']
    return '\n'.join(lines)


def write_phase_metrics_markdown(metrics, directory, run_name, completed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = format_phase_metrics_markdown(metrics, run_name, completed)
    (directory/'phase_metrics.md').write_text(text, encoding='utf-8')
    return text
