"""Read-only trajectory audit and reproducibility packaging; no rollout entry."""
from __future__ import annotations
import ast
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from .common import OUT, ROOT, ARCHIVE, DT, protected, sha, write_json


def historical_sources():
    """Recover only bytes that match the contemporaneous recorded SHA256."""
    pool = {}
    for directory in (ROOT/'developsuit/published_baselines_v2',
                      OUT/'source_versions/before_method_directory_layout',
                      OUT/'development_revisions/Z1_implementation_invalid_root_chart/source_before_fix'):
        for path in directory.rglob('*.py'):
            raw = path.read_bytes()
            pool[hashlib.sha256(raw).hexdigest()] = raw
    old = OUT/'development_revisions/Z1_implementation_invalid_root_chart/source_before_fix'
    pre_layout = OUT/'source_versions/before_method_directory_layout'
    zeng = (old/'zeng.py').read_text().replace(
        "        self.charts = [LocalChart(rotation(local['poses'][i])) for i in range(2)]\n",
        "        self.charts = [LocalChart(rotation(local['poses'][i])) for i in range(2)]\n"
        "        self.root_charts = [LocalChart(rotation(local['root_poses'][i])) for i in range(2)]\n"
    ).replace("root_chart = LocalChart().encode(local['root_poses'][i])",
              "root_chart = self.root_charts[i].encode(local['root_poses'][i])")
    runner = (old/'run_closed_loop.py').read_text().replace(
        '    directory.mkdir(exist_ok=True, parents=True)\n',
        '    directory.mkdir(exist_ok=True, parents=True)\n'
        "    write_json(directory/'source_hashes_at_run.json', {str(p.relative_to(ROOT)): sha(p)\n"
        "        for p in sorted((ROOT/'developsuit/published_baselines_v2').rglob('*.py'))})\n")
    tests = (old/'test_interfaces.py').read_text()
    final_tests = (pre_layout/'test_interfaces.py').read_text()
    pi_test = final_tests[final_tests.index('    def test_second_mobile_base_pi_yaw_uses_local_anchor'):
                          final_tests.index('    def test_follower_has_no_direct_root_source')]
    tests = tests.replace('    def test_follower_has_no_direct_root_source',
                          pi_test+'    def test_follower_has_no_direct_root_source')
    z3 = (pre_layout/'zeng.py').read_text().replace(
        'raw_stamp=time if index==8500 else time-DT', 'raw_stamp=time-DT')
    for text in (zeng, runner, tests, z3):
        raw = text.encode()
        pool[hashlib.sha256(raw).hexdigest()] = raw
    index = {}
    for branch in ('Z1_paper', 'Z2_sampled_bandwidth', 'Z3_inertia_coordinates'):
        manifest = json.loads((OUT/'closed_loop'/branch/'source_hashes_at_run.json').read_text())
        restored = {}
        for relative, digest in manifest.items():
            if digest not in pool:
                raise RuntimeError(f'Cannot recover exact recorded source: {branch} {relative} {digest}')
            dest = OUT/'source_versions/branches'/branch/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(pool[digest])
            assert sha(dest) == digest
            restored[relative] = dict(sha256=digest, stored=str(dest.relative_to(OUT)))
        index[branch] = restored
    index['L1_paper_scale'] = dict(
        contemporaneous_manifest_available=False,
        limitation='No whole-run source manifest was recorded at L1 start; do not invent one afterwards.',
        preserved_kernel=str((pre_layout/'liu.py').relative_to(OUT)),
        preserved_kernel_sha256=sha(pre_layout/'liu.py'),
        evidence='Kernel unchanged apart from import relocation; final code replays own 10.5/17/25s checkpoints bitwise.',
        measured_inputs_and_parameters='closed_loop/L1_paper_scale/')
    write_json(OUT/'source_version_index.json', index)
    return {k: len(v) for k, v in index.items() if k != 'L1_paper_scale'}


def same_npz(first, second):
    with np.load(first) as a, np.load(second) as b:
        if set(a.files) != set(b.files):
            raise AssertionError(f'Array keys differ: {first}, {second}')
        different = [k for k in a.files if not np.array_equal(a[k], b[k], equal_nan=True)]
        if different:
            raise AssertionError(f'Arrays differ: {first}, {second}: {different}')
        return len(a.files)


def main():
    before = json.loads((OUT/'protected_inputs_before.json').read_text())
    after = protected()
    assert after == before['files'], 'Frozen source/archive changed'
    assert subprocess.check_output(['git', 'diff', '--name-only'], cwd=ROOT).decode().strip() == ''
    write_json(OUT/'protected_inputs_after.json', dict(git_head=before['git_head'], files=after,
                                                       matches_before=True))
    source_counts = historical_sources()
    tests = json.loads((OUT/'v2_interface_tests.json').read_text())
    replay = json.loads((OUT/'own_checkpoint_replay_verification.json').read_text())
    probes = json.loads((OUT/'physical_probes_results.json').read_text())
    states = json.loads((OUT/'diagnostic_states_audit.json').read_text())['states']
    assert tests['passed'] and tests['tests'] == 8 and replay['passed']
    assert all(max(r['max_errors'].values()) == 0 for r in replay['results'])
    assert probes['status'] == 'A-PHYSICAL-EXECUTION-PASS' and len(probes['trials']) == 24
    assert all(t['samples'] == 250 and not t['failure'] and max(t['replay_max_errors'].values()) == 0
               for t in probes['trials'])
    assert all(r['measured_response_above_background'] and r['deterministic_background'] == 0
               for r in probes['responses'])
    assert all(s['weld_active'] == [True, True] and s['support_normal_peak_last100ms_N'] == 0
               and s['support_normal_impulse_last100ms_Ns'] == 0 and s['archive_object_max_abs_difference'] == 0
               for s in states.values())
    stage_a = []
    for state in ('S1', 'S2'):
        for interface in ('L', 'Z'):
            a = np.load(OUT/'probes'/f'{state}_{interface}_zero.npz')
            b = np.load(OUT/'probes'/f'{state}_{interface}_zero_repeat.npz')
            assert a.files == b.files
            # Wall-clock measurements are intentionally not deterministic.
            exact = [k for k in a.files if k != 'control_wall_s']
            assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in exact)
            stage_a.append(dict(state=state, interface=interface,
                                identical_zero_repeat_arrays=len(exact), actual_physics_steps=250))
    liu = OUT/'closed_loop/L1_paper_scale'
    # Original archive saves PRE-step states; the unchanged prep factory returns
    # POST-step states carrying that step's input. Align by physical time first.
    with np.load(liu/'pregrasp.npz') as new, np.load(ARCHIVE/'pregrasp_timeseries.npz') as old:
        np.testing.assert_allclose(new['time'][:-1], old['time'][1:], atol=2e-12, rtol=0)
        for left, right in [('qpos', 'qpos'), ('qvel', 'qvel_full'), ('object_pose', 'object_pose')]:
            np.testing.assert_array_equal(new[left][:-1], old[right][1:])
        np.testing.assert_array_equal(new['tau'], old['tau_applied'])
    pre_new = json.loads((liu/'pregrasp_audit.json').read_text())
    pre_old = json.loads((ARCHIVE/'pregrasp_audit.json').read_text())
    assert pre_new == pre_old
    archive_matches = dict(
        schedule_arrays=same_npz(liu/'task_schedule.npz', ARCHIVE/'generated_task_schedule.npz'),
        burst_arrays=same_npz(liu/'physical_burst.npz', ARCHIVE/'generated_physical_burst.npz'),
        pregrasp_aligned_state_arrays=3, pregrasp_aligned_state_samples=8499,
        pregrasp_input_samples_identical=8500, pregrasp_endpoint_audit_identical=True,
        pregrasp_logging_phase='V2 factory output post-step 0.001..8.5s; original archive pre-step 0..8.499s. Inputs correspond to same 8500 transitions.')
    branches = {}
    expected = {'L1_paper_scale': 23500, 'Z1_paper': 4, 'Z2_sampled_bandwidth': 72,
                'Z3_inertia_coordinates': 453}
    for name, steps in expected.items():
        directory = OUT/'closed_loop'/name
        for filename in ('task_schedule.npz', 'physical_burst.npz', 'pregrasp.npz'):
            same_npz(directory/filename, liu/filename)
        result = json.loads((directory/'run_result.json').read_text())
        data = np.load(directory/'closed_loop.npz')
        with np.load(directory/'pregrasp.npz') as pre:
            np.testing.assert_array_equal(pre['qpos'][-1], data['qpos'][0])
            np.testing.assert_array_equal(pre['qvel'][-1], data['qvel'][0])
        assert len(data['time']) == steps == result['valid_postgrasp_samples']
        np.testing.assert_array_equal(data['global_index'], np.arange(8500, 8500+steps))
        np.testing.assert_allclose(np.diff(data['time']), DT, atol=2e-14, rtol=0)
        assert abs(data['time'][0]-8.5) < 1e-8
        assert abs(result['end_time_s']-(8.5+steps*DT)) < 1e-8
        assert data['time'][-1] < 32 and result['end_time_s'] <= 32+1e-8
        assert np.all(data['weld_active']) and not np.any(data['solver_warning_count'])
        assert all(np.isfinite(data[k]).all() for k in data.files if data[k].dtype.kind in 'fci')
        assert data['F_I_phys'].shape == (steps, 12)
        peak = float(np.max(abs(data['tau_applied'])))
        assert peak < 80
        assert result['started_from_zero'] and not result['Ours_states_used'] and not result['Ours_outputs_used']
        assert not result['online_weld_force_used']
        assert sha(directory/'parameters.json') == result['parameter_file_sha256']
        np.testing.assert_allclose(data['raw_sensor_time'],
                                   data['time']-np.r_[0., np.full(steps-1, DT)], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(data['compensation_time'], data['evaluation_time'])
        age = data['communication_age_s']
        valid_age = age[age >= 0]
        assert valid_age.size and valid_age.min() >= DT-1e-9 and valid_age.max() <= .010000001
        branch = dict(actual_physics_steps=steps, completed_physical_time_s=result['end_time_s'],
                      legal_applied_torque_peak_Nm=peak, weld_valid_all=True, solver_warnings=0,
                      finite_all_numeric_arrays=True, no_control_weld_reaction=True,
                      parameters_sha256=result['parameter_file_sha256'],
                      frozen_inputs_equal=True)
        if name.startswith('Z'):
            assert result['failure']['reason'] == 'joint torque bound reached'
            proposed_peak = float(np.max(abs(np.asarray(result['failure']['proposed_tau']))))
            assert proposed_peak >= 80 and abs(result['failure']['time_s']-result['end_time_s']) < 1e-10
            assert np.min(data['zeng_tank']) >= 1 and np.max(data['zeng_tank']) <= 10
            branch.update(rejected_request_peak_Nm=proposed_peak, rejected_request_never_applied=True,
                          tank_bounds_pass=True)
        else:
            assert result['failure'] is None
            assert [r['time_s'] for r in result['checkpoints']] == [10.5, 17., 25., 32.]
            assert not np.any(data['torque_limited'])
            assert np.count_nonzero(data['correction_update']) == 588
            branch['own_checkpoints'] = [10.5, 17., 25., 32.]
        branches[name] = branch
    communication = json.loads((OUT/'communication_audit.json').read_text())
    assert all(r['max_frequency_budget_pass'] and r['latency_s'] == DT for r in communication.values())
    qualification = json.loads((OUT/'qualification_status.json').read_text())
    assert not qualification['formal36_run_this_round']
    assert qualification['next_formal36_ready'] == dict(liu=True, zeng=False)
    assert qualification['tuning'] == dict(liu_candidates_executed=1, zeng_candidates_executed=3)
    metric_rows=json.loads((OUT/'comparison_metrics.json').read_text())
    for row in metric_rows:
        if 'JI' in row:
            assert np.isclose(row['JI'],.5*row['duration_s']*row['Internal_weighted12D_RMS']**2,rtol=1e-14)
    assert len(list(OUT.glob('*.md'))) >= 11 and len(list((OUT/'figures').glob('*.png'))) == 5
    source_files = sorted(p for base in ('developsuit', 'demo', 'configs')
                          for p in (ROOT/base).rglob('*')
                          if p.is_file() and '__pycache__' not in p.parts)
    source_files += sorted(ROOT.glob('*.pdf'))
    source_files += sorted(p for p in ROOT.iterdir() if p.is_file() and
                           (p.suffix in ('.py', '.yml', '.yaml', '.toml') or p.name.startswith('requirements')))
    source_files = sorted(set(source_files))
    for path in (ROOT/'developsuit/published_baselines_v2').rglob('*.py'):
        ast.parse(path.read_text())
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_files}
    write_json(OUT/'source_hashes.json', source_hashes)
    versions = {}
    for package in ('numpy', 'scipy', 'mujoco', 'pin', 'pinocchio', 'matplotlib'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    write_json(OUT/'environment_versions.json', dict(
        python=sys.version, executable=sys.executable, platform=platform.platform(), packages=versions,
        timezone='Asia/Shanghai', packaged_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        git_head=before['git_head'], uncommitted_source='New V2 additions only; all tracked files unchanged',
        clock_scope='Measured local control includes local model/observer and controller; excludes safety, fresh evaluation, logging and mj_step.',
        branch_wall_scope='Post-pregrasp wrapper includes evaluation, safety, mj_step, checkpoints and archive writing; not a comparable controller kernel timer.'))
    with tarfile.open(OUT/'source_snapshots.tar.gz', 'w:gz') as archive:
        for path in source_files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        for path in sorted((OUT/'source_versions').rglob('*')):
            if path.is_file(): archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        for filename in ('parameter_candidates_frozen.json', 'parameter_freeze_amendment_Z3.json',
                         'source_hashes.json', 'source_version_index.json', 'environment_versions.json',
                         'protected_inputs_before.json'):
            path = OUT/filename
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    verification = dict(
        passed=True, protected_files=len(after), protected_inputs_unchanged=True,
        tracked_diff_empty=True, original_git_head=before['git_head'],
        interface_tests=tests, own_checkpoint_replay=replay,
        stage_A=dict(status=probes['status'], trials=24, horizons_s=[.01, .05, .25],
                     repeat_audits=stage_a, suspended_actual_support_verified=True,
                     only_diagnostic_Ours_states=True),
        exact_Ours_archive_input_matches=archive_matches, branches=branches,
        historical_Zeng_source_files_recovered_by_recorded_hash=source_counts,
        source_files=len(source_files), source_snapshot_sha256=sha(OUT/'source_snapshots.tar.gz'),
        source_layout_AST_equal_except_imports=True,
        weighted12D_RMS_JI_identity_pass=True,
        formal36_run_this_round=False, next_formal36_ready=qualification['next_formal36_ready'],
        limitations=['L1 lacks contemporaneous whole-run source manifest; exact kernel retained and checkpoints reproduce bitwise.',
                     'Z3 registered after handover-only evidence as a transparent third-candidate amendment.',
                     'Numerical tank bounds and local drive ranks do not establish closed-loop stability or passivity.',
                     'All physical results are deterministic single-case qualification, not multi-seed performance claims.'])
    write_json(OUT/'FINAL_VERIFICATION.json', verification)
    artifacts = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.name != 'artifact_hashes.json'}
    write_json(OUT/'artifact_hashes.json', artifacts)
    print(json.dumps(dict(passed=True, protected_files=len(after), artifacts=len(artifacts),
                          source_files=len(source_files), branches=list(branches)), ensure_ascii=False))


if __name__ == '__main__': main()
