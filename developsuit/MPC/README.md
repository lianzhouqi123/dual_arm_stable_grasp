# Distributed Internal-Force MPC

This module tunes only the six diagonal internal-force impedance channels. The
first move is converted as

```text
K_I = M_I * omega_I**2
B_I = 2 * M_I * zeta_I * omega_I
```

The project mapping is:

| MPC quantity | Project quantity |
| --- | --- |
| `F_I` | `PiBotEnv.active_internal_wrench_ee_world`, already a load-allocation residual |
| `x_ed` | `_desired_eef_from_object_reference(...)` output |
| `x_c` | `InternalForceImpedanceController.x_c_pose` |
| `dx_c` | `InternalForceImpedanceController.dx_c` |
| `x_e` | `PiBotEnv.eef_pose` |
| `M_I` | `InternalForceImpedanceController.mass` |
| control period | `PiBotEnv.timestep_control` |

Use the environment arm command mode `mpc_internal_force_impedance` (or the
demo option `--smc-reference-mode mpc`). Each arm keeps a `NeighborPlan` with
timestamp, sample time, frame, validity, and solver status. Plans are consumed
from the previous communication round; a stale or missing plan disables the
compatibility terms without blocking the NTSMC loop.

Each plan also carries the local `object->EEF` grasp pose. During prediction,
the local and neighbor EEF trajectories are transformed back to object poses
and twists, fused, and then mapped back to the local EEF. The compatibility
error used by the relative force model is therefore the local EEF deviation
from the fused object motion, rather than a raw EEF-to-EEF position error.

`relative_stiffness` and `relative_damping` are intentionally not inferred
from MuJoCo weld parameters. Supply identified values in `internal_force_mpc`
configuration when available. Zeros provide a local-only baseline.

The default backend is a bounded deterministic coordinate search with warm
start. `InternalForceMPC(..., solve_callback=...)` is the extension point for a
CasADi, OSQP, or acados backend without changing the prediction or control
interfaces.
