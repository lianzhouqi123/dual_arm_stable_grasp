"""Physical contact wrench algebra, ordered [Fx,Fy,Fz,Tx,Ty,Tz]."""
import numpy as np
from scipy.linalg import null_space


def skew(r):
    x, y, z = np.asarray(r, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def grasp_matrix(points, reference):
    points, reference = np.asarray(points, float), np.asarray(reference, float)
    if points.ndim != 2 or points.shape[1] != 3 or reference.shape != (3,):
        raise ValueError("expected n contact points and a three-dimensional reference")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(reference)):
        raise ValueError("nonfinite grasp geometry")
    blocks = []
    for p in points:
        b = np.eye(6)
        b[3:, :3] = skew(p-reference)
        blocks.append(b)
    return np.hstack(blocks)


def internal_projection(g):
    return np.eye(g.shape[1]) - g.T @ np.linalg.solve(g@g.T, g)


def sensor_to_contact(wrench_sensor, rotation_world_sensor, sensor_world, contact_world,
                      sign=1.):
    """Rotate axes then move moment reference S -> C; sign is action on object."""
    w = sign*np.asarray(wrench_sensor, float)
    f = rotation_world_sensor@w[:3]
    t = rotation_world_sensor@w[3:] + np.cross(sensor_world-contact_world, f)
    return np.r_[f, t]


def allocate(g, qs, epsilon=1e-10):
    n = g.shape[1]//6
    if np.shape(qs) != (n, 6, 6):
        raise ValueError("expected one 6x6 Q per contact")
    factors, s = [], np.zeros((6, 6))
    for i, q in enumerate(qs):
        if not np.allclose(q, q.T) or not np.all(np.isfinite(q)):
            raise ValueError("Q must be finite and symmetric")
        np.linalg.cholesky(q)
        gi = g[:, i*6:(i+1)*6]
        a = np.linalg.solve(q, gi.T)
        factors.append(a)
        s += gi@a
    return np.vstack([np.linalg.solve(s+epsilon*np.eye(6), a.T).T for a in factors]), s


def qualify(points, reference, com, phi, mass, inertia_world, thresholds):
    g = grasp_matrix(points, reference)
    p = internal_projection(g)
    null = null_space(g)
    rng = np.random.default_rng(thresholds["random_seed"])
    random = rng.normal(size=(g.shape[1], 512))
    length = .25
    output_scale = np.diag([1, 1, 1, 1/length, 1/length, 1/length])
    input_scale = np.kron(np.eye(len(points)), np.diag([1, 1, 1, length, length, length]))
    scaled = output_scale@g@input_scale
    # Qualification-only SPD weights, not claimed to be a frozen Primary law.
    qs = np.tile(np.eye(6), (len(points), 1, 1))
    a, s = allocate(g, qs)
    exact, _ = allocate(g, qs, epsilon=0.)
    gravity = np.array([0., 0., mass*9.81])
    gravity_w = np.r_[gravity, np.cross(com-reference, gravity)]
    alpha = np.array([.1, -.2, .05])
    acceleration = np.array([.2, -.1, .3])
    inertial = np.r_[mass*acceleration, inertia_world@alpha+np.cross(com-reference, mass*acceleration)]
    desired = np.column_stack((np.eye(6), gravity_w, inertial, rng.normal(size=(6, 128))))
    reconstructed = g@a@desired
    difference = reconstructed-desired
    radial = np.array([np.r_[-thresholds["preload_test_f0_n"]*np.array([np.cos(t), np.sin(t), 0.]),
                                np.zeros(3)] for t in phi]).ravel()
    shifted = grasp_matrix(points, com)
    # Independent direct force/moment sum catches wrong lever-arm signs/order.
    f = random[:, 0].reshape(-1, 6)
    direct = np.r_[f[:, :3].sum(axis=0),
                   sum((np.cross(pos-reference, w[:3])+w[3:] for pos, w in zip(points, f)), np.zeros(3))]
    rot = __import__('scipy').spatial.transform.Rotation.from_rotvec([.2, -.3, .1]).as_matrix()
    sensor = points[0]+np.array([.01, .02, -.2])
    contact_w = sensor_to_contact(random[:6, 0], rot, sensor, points[0])
    reference_w = sensor_to_contact(random[:6, 0], rot, sensor, reference)
    transform_residual = np.linalg.norm(g[:, :6]@contact_w-reference_w)
    mat = dict(shape=list(g.shape), rank=int(np.linalg.matrix_rank(g)), finite=bool(np.isfinite(g).all()),
               singular_values=np.linalg.svd(g, compute_uv=False).tolist(),
               characteristic_length_m=length, scaled_singular_values=np.linalg.svd(scaled, compute_uv=False).tolist(),
               scaled_condition=float(np.linalg.cond(scaled)),
               direct_wrench_sum_error=float(np.linalg.norm(g@random[:, 0]-direct)),
               sensor_rotation_reference_shift_error=float(transform_residual),
               allocation_shape=list(a.shape), Q=qs.tolist(), Q_min_eigenvalues=[1.]*len(points),
               Q_source="qualification SPD identity weights; no frozen Q allocation found in Primary",
               epsilon=1e-10, allocation_reconstruction_max_abs=float(np.abs(difference).max()),
               allocation_reconstruction_max_relative=float(np.max(np.linalg.norm(difference, axis=0)/np.maximum(1, np.linalg.norm(desired, axis=0)))),
               allocation_epsilon_bias_identity_error=float(np.linalg.norm(g@a-(np.eye(6)-1e-10*np.linalg.solve(s+1e-10*np.eye(6), np.eye(6))))),
               allocation_zero_epsilon_error=float(np.linalg.norm(g@exact-np.eye(6))),
               gravity_compensation_once=gravity_w.tolist(), inertia_compensation_once=inertial.tolist(),
               random_target_count=desired.shape[1])
    projection = dict(kernel_dimension=null.shape[1], nullspace_residual=float(np.linalg.norm(g@null)),
                      null_orthonormal_residual=float(np.linalg.norm(null.T@null-np.eye(null.shape[1]))),
                      idempotence=float(np.linalg.norm(p@p-p)), symmetry=float(np.linalg.norm(p-p.T)),
                      GP=float(np.linalg.norm(g@p)), random_internal_residual=float(np.linalg.norm(g@p@random)),
                      orthogonal_parts=float(np.linalg.norm(p@(np.eye(g.shape[1])-p))),
                      definition="Euclidean orthogonal projector in unscaled physical wrench coordinates")
    preload = dict(test_f0_n=thresholds["preload_test_f0_n"], contact_wrenches=radial.reshape(-1, 6).tolist(),
                   net_force=radial.reshape(-1, 6)[:, :3].sum(axis=0).tolist(),
                   object_wrench_about_reference=(g@radial).tolist(),
                   object_wrench_about_com=(shifted@radial).tolist(),
                   zero_wrench_norm=float(np.linalg.norm(g@radial)),
                   direction="robot on payload; world axes; moments about respective rim contacts",
                   certified_minimum_friction_preload=False)
    return mat, projection, preload, dict(G=g, P=p, null_basis=null, allocation=a,
                                         targets=desired, reconstructed=reconstructed, random_wrenches=random)
