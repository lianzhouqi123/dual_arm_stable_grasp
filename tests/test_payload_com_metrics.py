"""Reference-point regression tests, including the manuscript's immutable RAW."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from analysis.payload_com_metrics import com_tracking

ROOT = Path(__file__).resolve().parents[1]


def test_both_actual_and_desired_attitudes_transport_the_offset():
    offset = np.array([.02, 0., .008])
    actual = np.array([[.001, .002, 0., 1., 0., 0., 0.]])
    desired = actual.copy()
    desired[:, :3] = 0.
    q = Rotation.from_euler('z', 90, degrees=True).as_quat()
    desired[:, 3:] = q[[3, 0, 1, 2]]
    tracking = com_tracking(actual, desired, offset_body=offset)
    np.testing.assert_allclose(tracking['error_world_m'], [[.021, -.018, 0.]], atol=1e-15)
    np.testing.assert_allclose(tracking['actual_com_world'], [[.021, .002, .008]])
    np.testing.assert_allclose(tracking['desired_com_world'], [[0., .02, .008]], atol=1e-15)
    assert not np.isclose(tracking['error_norm_mm'][0], np.sqrt(5))


def test_inferred_offset_is_rigid_and_quaternion_sign_invariant():
    q = Rotation.from_euler('xyz', [[0., 0., 0.], [.1, -.2, .4]]).as_quat()
    actual = np.c_[np.zeros((2, 3)), q[:, [3, 0, 1, 2]]]
    desired = actual.copy()
    desired[:, :3] += [.001, .002, -.003]
    com = Rotation.from_quat(q).apply([.02, 0., .008])
    actual[1, 3:] *= -1
    tracking = com_tracking(actual, desired, actual_com_world=com)
    np.testing.assert_allclose(tracking['offset_body_m'], [.02, 0., .008], atol=1e-15)
    np.testing.assert_allclose(tracking['error_world_m'], [[-.001, -.002, .003]] * 2, atol=1e-15)
    com[1, 0] += .001
    with pytest.raises(ValueError, match='fixed body offset'):
        com_tracking(actual, desired, actual_com_world=com)


def test_missing_com_is_not_silently_evaluated_at_body_origin():
    pose = np.array([[0., 0., 0., 1., 0., 0., 0.]])
    with pytest.raises(ValueError, match='Need recorded actual COM'):
        com_tracking(pose, pose)


@pytest.mark.parametrize('kind,case,rms,peak', [
    ('ablation', 'B0', .8171670290817192, 2.2004988330059225),
    ('ablation', 'B1', 2.15000022020518, 5.63615681895593),
    ('ablation', 'B2', 2.1567060229928994, 5.640385624274392),
    ('ablation', 'B3', .8166322978274388, 2.2095837156241185),
    ('generalization', 'G1', 1.997253166667258, 4.036971647948236),
    ('generalization', 'G2', .7426633473898319, 1.9326347166859417),
    ('generalization', 'G3', .8257978976431192, 2.1096327716186214),
    ('generalization', 'G4', .679346196026124, 1.4796292354465121),
])
def test_manuscript_raw_com_position(kind, case, rms, peak):
    if kind == 'ablation':
        path = ROOT / f'results/ablation_b0_b3_rounded_25s_20261109/raw/{case}/closed_loop.npz'
        from demo._ablation_paper_v3.evaluate import position_tracking
        keys = ('object_pose', 'desired_pose', 'evaluation_payload_COM_world', 'global_index')
        tick_key = 'global_index'
    else:
        paths = list((ROOT / 'results/generalization_rounded_25s_20261109/raw').glob(f'{case}_*_RAW.npz'))
        path = paths[0] if paths else ROOT / 'missing'
        from developsuit.ch5_4_generalization.evaluate import position_tracking
        keys = ('payload_pos', 'payload_quat', 'payload_pos_des', 'payload_quat_des', 'payload_COM_world', 'task_tick')
        tick_key = 'task_tick'
    if not path.exists():
        pytest.skip('Manuscript RAW archive is not installed')
    with np.load(path, allow_pickle=False) as z:
        raw = {key: z[key] for key in keys}
    tracking = position_tracking(raw)
    mask = (raw[tick_key] >= 17000) & (raw[tick_key] < 25000)
    assert mask.sum() == 8000
    error = tracking['error_norm_mm'][mask]
    assert np.sqrt(np.mean(error ** 2)) == pytest.approx(rms, abs=1e-10)
    assert error.max() == pytest.approx(peak, abs=1e-10)
    np.testing.assert_allclose(tracking['offset_body_m'], [.02, 0., .008], atol=1e-14)


def test_scenario_window_updates_reach_already_imported_evaluators():
    from demo._ablation_paper_v3 import common, evaluate
    original = dict(common.WINDOWS)
    try:
        common.configure_windows('circle_with_noise')
        assert evaluate.WINDOWS == {'Circle': (17000, 25000)}
        common.configure_windows('legacy_36s')
        assert evaluate.WINDOWS['Disturbance'] == (26000, 32000)
    finally:
        common.WINDOWS.clear()
        common.WINDOWS.update(original)
