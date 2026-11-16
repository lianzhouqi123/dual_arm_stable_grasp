"""Payload COM tracking, independent of controllers and wrench conventions.

Poses are [x, y, z, qw, qx, qy, qz], in metres and world axes.
The same fixed body-to-COM offset is rotated by each pose's own attitude.
"""
import numpy as np
from scipy.spatial.transform import Rotation


POSITION_DEFINITION = {
    'reference_point': 'payload_COM',
    'vector_error': 'actual_COM_world - desired_COM_world',
    'desired_COM': 'desired_body_position + desired_rotation @ COM_offset_body',
    'scalar_error': 'Euclidean norm of COM vector error',
    'rms': 'sqrt(mean(scalar_error_mm**2)) over the complete evaluation window',
    'peak': 'max(scalar_error_mm) over the complete evaluation window',
    'wrench_convention': 'unchanged; position evaluation does not redefine contact wrenches',
}


def com_tracking(actual_pose, desired_pose, *, actual_com_world=None,
                 offset_body=None, tolerance_m=1e-9):
    """Return COM positions, actual-minus-desired errors, and offset diagnostics.

    Infer the rigid offset from recorded actual COM when no frozen model offset
    is supplied. Reject a changing offset instead of silently mixing frames or
    timestamps. Never infer it from performance or tune it for lower error.
    """
    actual = np.asarray(actual_pose, dtype=float)
    desired = np.asarray(desired_pose, dtype=float)
    if actual.ndim != 2 or actual.shape[1] != 7 or desired.shape != actual.shape or not len(actual):
        raise ValueError('Need matching nonempty (N, 7) actual and desired body poses')
    if not np.isfinite(actual).all() or not np.isfinite(desired).all():
        raise ValueError('COM tracking requires finite actual and desired body poses')
    ra = Rotation.from_quat(actual[:, [4, 5, 6, 3]])
    rd = Rotation.from_quat(desired[:, [4, 5, 6, 3]])
    measured = None
    if actual_com_world is not None:
        measured = np.asarray(actual_com_world, dtype=float)
        if measured.shape != (len(actual), 3) or not np.isfinite(measured).all():
            raise ValueError('Recorded actual COM must be finite with shape (N, 3)')
    if offset_body is None:
        if measured is None:
            raise ValueError('Need recorded actual COM or a frozen body-to-COM offset')
        local_offsets = ra.inv().apply(measured - actual[:, :3])
        offset_body = np.median(local_offsets, axis=0)
    offset = np.asarray(offset_body, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('The rigid body-to-COM offset must be one finite 3-vector')
    reconstructed = actual[:, :3] + ra.apply(offset)
    reconstruction_error = 0. if measured is None else float(np.max(np.linalg.norm(reconstructed - measured, axis=1)))
    if reconstruction_error > tolerance_m:
        raise ValueError(f'Recorded COM is inconsistent with a fixed body offset: {reconstruction_error:g} m')
    actual_com = reconstructed if measured is None else measured
    desired_com = desired[:, :3] + rd.apply(offset)
    error = actual_com - desired_com
    return dict(actual_com_world=actual_com, desired_com_world=desired_com,
                error_world_m=error, error_norm_mm=1000 * np.linalg.norm(error, axis=1),
                offset_body_m=offset, reconstruction_max_m=reconstruction_error)
