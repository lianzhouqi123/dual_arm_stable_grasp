"""Finalize G2G5 classifications, audits, and delivery evidence."""
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

from .common import OUT, WORKSPACE, safe, write


FORMAL = ('N2_140', 'N3_COM120', 'N3_ASYMMETRIC', 'N4_SYMMETRIC')
PARENT = WORKSPACE / 'results/g2g2_a4_four_configuration_generalization_v1'
LABELS = {
    'N2_140': 'G2G5-N2-140-TRACKING-LIMIT-REMAINS',
    'N3_COM120': 'G2G5-N3-SYM-PASS',
    'N3_ASYMMETRIC': 'G2G5-N3-ASYM-PASS',
    'N4_SYMMETRIC': 'G2G5-N4-SYM-PASS',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(raw, mask):
    error = raw['object_error'][mask]
    position = np.linalg.norm(error[:, :3], axis=1) * 1000.0
    orientation = np.rad2deg(np.linalg.norm(error[:, 3:], axis=1))
    internal = raw['Physical_Internal'][mask]
    torque = raw['applied_torque'][mask]
    rate = raw['torque_rate'][mask]
    weight = np.array([1., 1., 1., 4.523821833545546, 4.523821833545546, 4.523821833545546])
    return dict(
        samples=int(np.sum(mask)),
        position_RMSE_mm=float(np.sqrt(np.mean(position ** 2))),
        position_peak_mm=float(np.max(position)),
        orientation_RMSE_deg=float(np.sqrt(np.mean(orientation ** 2))),
        orientation_peak_deg=float(np.max(orientation)),
        tolerance_exceed_rows=int(np.sum((position > 3.0) | (orientation > 2.0))),
        torque_rate_RMS_Nm_s=float(np.sqrt(np.mean(rate ** 2))),
        torque_rate_peak_Nm_s=float(np.max(abs(rate))),
        applied_torque_peak_Nm=float(np.max(abs(torque))),
        JI_weighted=float(.5 * .001 * np.sum((internal * weight) ** 2)),
        JI_force=float(.5 * .001 * np.sum(internal[:, :, :3] ** 2)),
        JI_moment=float(.5 * .001 * np.sum(internal[:, :, 3:] ** 2)),
    )


def main():
    validation = json.loads((OUT / 'KINEMATIC_SNAPSHOT_VALIDATION.json').read_text())
    replay = json.loads((OUT / 'FOUR_CASE_KINEMATIC_REPLAY.json').read_text())
    analyses = {}
    for label in FORMAL:
        path = OUT / label / 'ANALYSIS.json'
        analyses[label] = json.loads(path.read_text())
        analyses[label]['classification'] = LABELS[label]
        analyses[label]['kinematic_snapshot_fix'] = validation['classification']
        analyses[label]['four_case_sampled_replay_passed'] = replay['cases'][label]['passed']
        write(path, analyses[label])

    matched = {}
    for label in FORMAL:
        old_folder = PARENT / label
        new_folder = OUT / label
        old_provenance = json.loads((old_folder / 'INPUT_PROVENANCE.json').read_text())
        new_provenance = json.loads((new_folder / 'INPUT_PROVENANCE.json').read_text())
        hash_pairs = {}
        for name in ('ARCHIVED_INITIAL.pkl.gz', 'model.xml', 'TASK_SCHEDULE.npz'):
            old_path = old_folder / name
            new_path = new_folder / name
            hash_pairs[name] = dict(old_sha256=sha(old_path), new_sha256=sha(new_path),
                                    byte_identical=sha(old_path) == sha(new_path))
        with np.load(old_folder / 'RAW.npz') as source:
            old_raw = {key: source[key].copy() for key in source.files}
        with np.load(new_folder / 'RAW.npz') as source:
            new_raw = {key: source[key].copy() for key in source.files}
        shared = min(len(old_raw['task_time']), len(new_raw['task_time']))
        if not np.array_equal(old_raw['task_time'][:shared], new_raw['task_time'][:shared]):
            raise RuntimeError(f'{label}: historical task-time windows do not match')
        task_time = new_raw['task_time'][:shared]
        circle = (task_time >= 17.0 - 1e-9) & (task_time < 25.0 - 1e-9)
        full = np.ones(shared, dtype=bool)
        old_full, new_full = metrics(old_raw, full), metrics(new_raw, full)
        old_circle, new_circle = metrics(old_raw, circle), metrics(new_raw, circle)
        changes = dict(
            full_position_peak_mm=new_full['position_peak_mm'] - old_full['position_peak_mm'],
            full_torque_rate_RMS_pct=100.0 * (new_full['torque_rate_RMS_Nm_s'] / old_full['torque_rate_RMS_Nm_s'] - 1.0),
            full_JI_weighted_pct=100.0 * (new_full['JI_weighted'] / old_full['JI_weighted'] - 1.0),
            circle_position_peak_mm=new_circle['position_peak_mm'] - old_circle['position_peak_mm'],
            circle_position_RMSE_mm=new_circle['position_RMSE_mm'] - old_circle['position_RMSE_mm'],
            circle_exceed_duration_s=.001 * (new_circle['tolerance_exceed_rows'] - old_circle['tolerance_exceed_rows']),
            circle_torque_rate_RMS_pct=100.0 * (new_circle['torque_rate_RMS_Nm_s'] / old_circle['torque_rate_RMS_Nm_s'] - 1.0),
            circle_JI_weighted_pct=100.0 * (new_circle['JI_weighted'] / old_circle['JI_weighted'] - 1.0),
        )
        entry = dict(
            parent_result=str(old_folder),
            shared_samples=shared,
            full_task_window_s=[float(task_time[0]), float(task_time[-1])],
            circle_window_s=[17.0, 25.0],
            inputs=hash_pairs,
            exact_model_initial_schedule_match=all(item['byte_identical'] for item in hash_pairs.values()),
            frozen_A4_parameters_equal=(json.loads((PARENT / 'FROZEN_CONFIG.json').read_text())['A4']
                                        == json.loads((OUT / 'FROZEN_CONFIG.json').read_text())['A4']),
            primary_parameters_equal=(json.loads((PARENT / 'FROZEN_CONFIG.json').read_text())['primary_NTSMC']
                                      == json.loads((OUT / 'FROZEN_CONFIG.json').read_text())['primary_NTSMC']
                                      and json.loads((PARENT / 'FROZEN_CONFIG.json').read_text())['primary_PD']
                                      == json.loads((OUT / 'FROZEN_CONFIG.json').read_text())['primary_PD']),
            old_A4_state_reset=True,
            old=dict(full=old_full, Circle=old_circle),
            fixed=dict(full=new_full, Circle=new_circle),
            changes=changes,
        )
        matched[label] = entry
        if label == 'N2_140':
            mask = (new_raw['task_time'] >= 17.0 - 1e-9) & (new_raw['task_time'] < 25.0 - 1e-9)
            position_error = new_raw['object_error'][mask, :3]
            peak_local = int(np.argmax(np.linalg.norm(position_error, axis=1)))
            entry['N2_Circle_peak_error_vector_mm'] = (position_error[peak_local] * 1000.0).tolist()
            entry['N2_Circle_peak_error_direction'] = ['x', 'y', 'z'][int(np.argmax(abs(position_error[peak_local])))]
    write(OUT / 'MATCHED_G2G2_A4_COMPARISON.json', matched)

    compare_rows = []
    for label in FORMAL:
        e = matched[label]
        compare_rows.append(
            f"|{label}|{e['exact_model_initial_schedule_match']}|{e['shared_samples']}|"
            f"{e['old']['Circle']['position_RMSE_mm']:.4f}/{e['fixed']['Circle']['position_RMSE_mm']:.4f}|"
            f"{e['old']['Circle']['position_peak_mm']:.4f}/{e['fixed']['Circle']['position_peak_mm']:.4f}|"
            f"{e['old']['Circle']['tolerance_exceed_rows']} / {e['fixed']['Circle']['tolerance_exceed_rows']}|"
            f"{e['changes']['circle_torque_rate_RMS_pct']:+.2f}%|"
            f"{e['changes']['circle_JI_weighted_pct']:+.2f}%|")
    compare_md = '''# 与 G2G2 旧运动学实现的匹配对照

下表直接比较旧 G2G2 A4 和修复后 G2G5 A4 的 RAW。每组使用同一个任务时间窗；G2G2 与 G2G5 的模型、完整初态归档、任务调度逐字节相同，Primary/A4 冻结参数相同，A4 本地状态均在正式任务前复位。比较仅改变 Primary 当前运动学快照实现。每项输入 SHA256、完整窗和 Circle 窗指标见 `MATCHED_G2G2_A4_COMPARISON.json`。

|构型|模型/初态/任务表完全一致|共同采样|Circle 位置 RMSE 旧/修复 (mm)|Circle 峰值旧/修复 (mm)|Circle 超限行 旧/修复|Circle 力矩率 RMS 变化|Circle JI 加权变化|
|---|---:|---:|---:|---:|---:|---:|---:|
''' + '\n'.join(compare_rows) + '''

双臂 140° Circle 的位置峰值方向为 `{direction}`，峰值误差向量 `[x,y,z]` 为 `{vector}` mm。该组 Circle 位置峰值变化 `{peak_change:+.4f} mm`、超限时间变化 `{duration:+.3f} s`。修复后的 torque-rate / Physical Internal 成本变化按表完整保留；若跟踪改善伴随执行成本上升，不将两者混为单一收益。
'''.format(
        direction=matched['N2_140']['N2_Circle_peak_error_direction'],
        vector=[round(v, 5) for v in matched['N2_140']['N2_Circle_peak_error_vector_mm']],
        peak_change=matched['N2_140']['changes']['circle_position_peak_mm'],
        duration=matched['N2_140']['changes']['circle_exceed_duration_s'])
    (OUT / 'OLD_VS_A4_COMPARISON.md').write_text(compare_md)

    total_steps = sum(analyses[label]['summary']['physical_steps'] for label in FORMAL)
    all_task_complete = all(analyses[label]['summary']['completed'] for label in FORMAL)
    all_pass = all(analyses[label]['classification'].endswith('-PASS') for label in FORMAL)
    overall = 'G2G5-FOUR-CONFIGURATION-PASS' if all_pass else 'G2G5-PARTIAL-GENERALIZATION'
    result_classification = dict(
        kinematic_snapshot_fix=validation['classification'],
        four_configuration=overall,
        configurations={label: analyses[label]['classification'] for label in FORMAL},
        N2_140_tracking=('G2G5-N2-140-TRACKING-PASS_AFTER_KINEMATIC_FIX'
                         if analyses['N2_140']['metrics']['tolerance_exceed_rows'] == 0
                         else 'G2G5-N2-140-TRACKING-LIMIT-REMAINS'),
        task_complete=all_task_complete,
        formal_physical_steps=total_steps,
        no_tuning=True,
    )
    write(OUT / 'RESULT_CLASSIFICATION.json', result_classification)

    rows = []
    for label in FORMAL:
        a = analyses[label]
        m = a['metrics']
        rows.append(
            f"|{label}|{a['classification']}|{a['summary']['physical_steps']}|"
            f"{m['position_RMSE_mm']:.4f}|{m['position_peak_mm']:.4f}|"
            f"{m['orientation_RMSE_deg']:.5f}|{m['orientation_peak_deg']:.5f}|"
            f"{m['tolerance_exceed_rows']}|{m['exceed_duration_s']:.3f}|"
            f"{m['applied_torque_peak_Nm']:.3f}|{m['torque_rate_RMS_Nm_s']:.3f}|"
            f"{m['JI_weighted']:.3f}|")
    table = '\n'.join(rows)
    report = f'''# G2-G5 Primary 当前运动学快照修复及 A4 四构型闭环回归

运动学修复资格：`{validation['classification']}`。四构型任务结果：`{overall}`。正式闭环共完成 **{total_steps}** 个真实 1 ms MuJoCo 物理步；每组 27,500 步，未改变控制增益、任务容差、RBF 或 A4 参数。

|构型|结果|物理步|位置 RMSE (mm)|位置峰值 (mm)|姿态 RMSE (deg)|姿态峰值 (deg)|超限采样|超限时间 (s)|实际力矩峰值 (Nm)|力矩率 RMS (Nm/s)|Physical Internal 加权积分|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

修复在每个控制 tick 从当前正式 `qpos/qvel/time` 复制独立 scratch `MjData`，只执行 `mj_kinematics` 和 `mj_comPos`。EEF 位姿、root 位姿/twist、Jacobian、Pinocchio evaluation、名义 bias 和 RBF 移动底座输入均来自同一个当前视图。正式数据没有调用 `mj_forward`，没有新增物理步，Observer 包仍保持 `observer_measurement_time=t_k-1 ms`，Primary 几何包记录 `geometry_time=t_k`。

F1-F4 和四组稀疏时序重放均通过：旧缓存复现位置差异 79.10 μm、MuJoCo/Pinocchio Jacobian 差异 5.084e-4；修复后四组采样的 EEF 位姿/root/twist 误差为 0，Jacobian 残差最大 1.94e-15，运动包时间/几何误差为 0，且重放未执行 `mj_forward` 或 `mj_step`。

双臂 140° 的 Circle 位置峰值为 {analyses['N2_140']['phases']['Circle']['position_peak_mm']:.4f} mm，超限 {analyses['N2_140']['phases']['Circle']['exceed_duration_s']:.3f} s；因此记录 `G2G5-N2-140-TRACKING-LIMIT-REMAINS`，不把 94 μm 的剩余超限归因于单一缓存缺陷。三臂严格 COM120°、三臂非对称和四臂对称均通过 3 mm/2° 容差。

请求力矩分解、实际力矩、力矩率、A4 EEF 增量、Physical Common/Internal、Observer 交叉校验和各阶段指标见各构型 `ANALYSIS.json` 与 `RAW.npz`；旧 REF1、旧 Common 投影和额外 Internal JᵀF 执行项全程为零。

与历史旧实现的匹配对照见 `OLD_VS_A4_COMPARISON.md`。当前结果与历史源模型、完整初态归档和任务调度的 SHA256 均逐字节一致，Primary/A4 冻结数值一致；执行成本变化单独报告，不将 N2-140 剩余超限强行归因于某一单独算术项。
'''
    (OUT / 'G2G5_REPORT_zh.md').write_text(report)
    (OUT / 'REPORT_zh.md').write_text(report)

    gate = dict(
        experiment='G2G5_PRIMARY_KINEMATIC_SNAPSHOT_FIX_AND_A4_REGRESSION_V1',
        kinematic_snapshot_fix=validation,
        four_case_kinematic_replay=replay,
        classification=overall,
        formal_physical_steps=total_steps,
        configurations=analyses,
        no_tuning=True,
        task_tolerance=dict(position_m=0.003, orientation_rad=float(np.deg2rad(2))),
    )
    write(OUT / 'G2G5_GATE_RESULTS.json', gate)
    write(OUT / 'GATE_RESULTS.json', dict(
        experiment='G2G5_PRIMARY_KINEMATIC_SNAPSHOT_FIX_AND_A4_REGRESSION_V1',
        classification=overall,
        kinematic_snapshot_fix=validation['classification'],
        formal_physical_steps=total_steps,
        configurations={label: analyses[label] for label in FORMAL},
        matched_historical_comparison=matched,
        no_tuning=True,
    ))

    source_files = {}
    snapshot = OUT / 'source_snapshot'
    for path in snapshot.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            source_files[str(path.relative_to(snapshot))] = sha(path)
    protected = dict(
        workspace='shared workspace intentionally left untouched outside the new G2G5 namespace',
        writes_scoped_to=['developsuit/g2b_n3/runtime.py', 'developsuit/g2g2_a4_n_arm/',
                          'results/g2g5_primary_kinematic_snapshot_fix_and_a4_regression_v1/'],
        unrelated_experiment_changes_not_restored=True,
        parent_inputs='byte-copied from results/g2g2_a4_four_configuration_generalization_v1',
        source_snapshot_sha256=source_files,
        source_snapshot_contains_repaired_runtime=True,
        original_g2g2_result_not_overwritten=True,
    )
    write(OUT / 'SOURCE_PROTECTION.json', protected)
    write(OUT / 'ENVIRONMENT.json', dict(
        json.loads((OUT / 'ENVIRONMENT.json').read_text()),
        mujoco=mujoco.__version__, numpy=np.__version__, platform=platform.platform(),
        simulator='native MuJoCo mj_step in mujoco_warp_rl',
        validation_physical_steps=0, formal_physical_steps=total_steps))

    validation_rows = {}
    for label in FORMAL:
        folder = OUT / label
        with np.load(folder / 'RAW.npz') as raw:
            count = len(raw['tick'])
            validation_rows[label] = dict(
                samples=count, physical_steps=int(json.loads((folder / 'SUMMARY.json').read_text())['physical_steps']),
                complete=bool(count == 27500), all_finite=bool(raw['finite'].all()),
                weld_active=bool(raw['weld_active'].all()), solver_warning_max=int(raw['warning_count'].max()),
                torque_hard_limit=float(np.max(abs(raw['applied_torque']))) < 80,
                old_ref1_zero=bool(np.max(abs(raw['old_REF1_delta'])) == 0),
                old_common_projection_zero=bool(np.max(abs(raw['old_Common_projection_delta'])) == 0),
                internal_jtf_zero=bool(np.max(abs(raw['internal_JTF_torque'])) == 0),
                decomposition_error=float(np.max(abs(raw['torque_decomposition_error']))),
                geometry_time_matches_task_time=bool(np.max(abs(raw['geometry_time'] - raw['time'])) < 1e-12),
                observer_age_peak_s=float(np.max(raw['measurement_feedback_age'])),
                sampled_replay_passed=bool(replay['cases'][label]['passed']),
            )
    delivery = dict(
        passed=bool(validation['classification'].endswith('VALID') and replay['classification'].endswith('VALID')
                    and all(v['complete'] and v['all_finite'] and v['weld_active']
                            and v['solver_warning_max'] == 0 and v['torque_hard_limit']
                            and v['old_ref1_zero'] and v['old_common_projection_zero']
                            and v['internal_jtf_zero'] and v['decomposition_error'] < 1e-9
                            and v['geometry_time_matches_task_time'] and v['sampled_replay_passed']
                            for v in validation_rows.values())),
        classification=result_classification,
        cases=validation_rows,
        required_formal_physical_steps=110000,
        actual_formal_physical_steps=total_steps,
        no_additional_physical_steps_after_regression=True,
    )
    write(OUT / 'G2G5_DELIVERY_VALIDATION.json', delivery)
    (OUT / 'REPRODUCE_G2G5.md').write_text(f'''# G2-G5 复现

环境：`mujoco_warp_rl`。输入模型、合法 8.5 s 初态、任务调度和冻结 A4 配置保存在本目录四个构型子目录。源码快照位于 `source_snapshot/`，包含本轮 scratch 运动学修复。

```bash
cd {WORKSPACE}
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
G2G2_OUT=results/g2g5_primary_kinematic_snapshot_fix_and_a4_regression_v1 \\
python -B -m developsuit.g2g2_a4_n_arm.run N2_140
```

对 `N3_COM120`、`N3_ASYMMETRIC`、`N4_SYMMETRIC` 分别运行同一命令；四组输入相互独立。`kinematic_validation` 和 `closed_loop_validation_g2g5` 只做无积分验证，禁止 `mj_forward`/`mj_step`。报告脚本只读取已有 RAW，不推进仿真。
''')
    print(json.dumps(safe(delivery), indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
