"""Prepare an isolated G2G5 snapshot-fix regression directory.

The four inputs are byte-copied from the completed G2G2 A4 run.  This keeps
the historical mechanical, Primary, Observer, schedule, and model states
matched while giving the repaired runtime its own result namespace.
"""
import shutil
import subprocess
import sys
from .common import *


LABELS = ('N2_140', 'N3_COM120', 'N3_ASYMMETRIC', 'N4_SYMMETRIC')
SOURCE_RUN = WORKSPACE / 'results/g2g2_a4_four_configuration_generalization_v1'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    source_snapshot = SOURCE_RUN / 'source_snapshot'
    snapshot = OUT / 'source_snapshot'
    for folder in ('developsuit', 'demo', 'configs', 'results'):
        shutil.copytree(source_snapshot / folder, snapshot / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # The snapshot must contain the actual repaired implementation used below.
    for relative in ('developsuit/g2b_n3/runtime.py',
                     'developsuit/g2g2_a4_n_arm/runtime.py',
                     'developsuit/g2g2_a4_n_arm/prepare_g2g5.py',
                     'developsuit/g2g2_a4_n_arm/kinematic_validation.py'):
        source = WORKSPACE / relative
        if source.exists():
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    protected = {
        str(path.relative_to(WORKSPACE)): sha(path)
        for base in ('developsuit', 'demo', 'configs')
        for path in (WORKSPACE / base).rglob('*')
        if path.is_file() and '__pycache__' not in path.parts
    }
    write(OUT / 'SOURCE_HASHES_BEFORE.json', protected)
    (OUT / 'WORKSPACE_DIFF_BEFORE.patch').write_bytes(
        subprocess.check_output(['git', 'diff', '--binary'], cwd=WORKSPACE))
    write(OUT / 'WORKSPACE_BEFORE.json', dict(
        status=subprocess.check_output(['git', 'status', '--porcelain=v1'],
                                       cwd=WORKSPACE, text=True)))
    frozen = read(SOURCE_RUN / 'FROZEN_CONFIG.json')
    frozen.update({
        'experiment': 'G2G5_PRIMARY_KINEMATIC_SNAPSHOT_FIX_AND_A4_REGRESSION_V1',
        'parent_experiment': frozen.get('experiment'),
        'kinematic_snapshot_fix': {
            'source': 'private scratch MjData copied from current production state',
            'refresh': 'mj_kinematics and mj_comPos(scratch) once per control tick',
            'formal_data_forward_calls': 0,
            'observer_measurement_time_preserved': True,
        },
        'requested_steps_per_case': 27500,
        'no_tuning': True,
    })
    write(OUT / 'FROZEN_CONFIG.json', frozen)
    write(OUT / 'LEGACY_A4_PARAMETERS.json', read(SOURCE_RUN / 'LEGACY_A4_PARAMETERS.json'))
    inputs = {}
    for label in LABELS:
        source = SOURCE_RUN / label
        target = OUT / label
        target.mkdir()
        for name in ('ARCHIVED_INITIAL.pkl.gz', 'model.xml', 'TASK_SCHEDULE.npz',
                     'INPUT_PROVENANCE.json'):
            shutil.copy2(source / name, target / name)
        inputs.update({
            str((source / name).relative_to(WORKSPACE)): sha(source / name)
            for name in ('ARCHIVED_INITIAL.pkl.gz', 'model.xml', 'TASK_SCHEDULE.npz')
        })
        provenance = read(target / 'INPUT_PROVENANCE.json')
        provenance.update(parent_result=str(source), kinematic_snapshot_fix=True,
                          historical_input_match=True)
        write(target / 'INPUT_PROVENANCE.json', provenance)
    write(OUT / 'INPUT_HASHES_BEFORE.json', inputs)
    write(OUT / 'ENVIRONMENT.json', dict(
        python=sys.version, executable=sys.executable, environment='mujoco_warp_rl',
        client_date='2026-10-28', timezone='Asia/Shanghai',
        parent_result=str(SOURCE_RUN), labels=list(LABELS)))
    (OUT / 'PIP_FREEZE.txt').write_bytes(
        subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    print(OUT, flush=True)


if __name__ == '__main__':
    main()
