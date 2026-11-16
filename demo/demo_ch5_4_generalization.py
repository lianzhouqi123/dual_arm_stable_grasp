"""启动第五章5.4泛化实验。"""
from pathlib import Path
import sys
import os

# ============================================================
# 泛化实验启动超参数；修改这里后直接运行本文件即可。
# ============================================================
ENABLE_LIVE_VIEWER = False  # 是否在物理仿真过程中打开MuJoCo可视化窗口
EXPERIMENT_SCENARIO = "circle_with_noise"  # circle_with_noise：17–25s circle+滤波白噪声，25s结束；legacy_36s：原36s场景
SCENES_TO_SIMULATE = ("G1", "G2", "G3", "G4")  # 要仿真的场景；G1双臂、G2三臂对称、G3三臂非对称、G4四臂；默认全仿
RUN_MODE = "run-all"  # run-all：只仿真并保存结果；prepare-only：只准备输入
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[1] / "results/ch5_4_a4_generalization_10hz10mm_grasp23mm_axis_v2"  # 本次实验输出目录

# Passive viewer需要图形后端；无窗口运行时使用EGL，避免在导入MuJoCo前锁定错误后端。
_CLI_HEADLESS = "--headless" in sys.argv
_CLI_VIEWER = "--viewer" in sys.argv
_USE_VIEWER = _CLI_VIEWER or (len(sys.argv) == 1 and ENABLE_LIVE_VIEWER)
if _USE_VIEWER and not _CLI_HEADLESS:
    os.environ.pop("MUJOCO_GL", None)
else:
    os.environ["MUJOCO_GL"] = "egl"

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from developsuit.ch5_4_generalization.run import main


def _configured_argv():
    """Return CLI arguments from the top-of-file configuration when none were supplied."""
    if len(sys.argv) > 1:
        return None
    argv = [f"--{RUN_MODE}", "--output", str(OUTPUT_DIRECTORY)]
    if tuple(SCENES_TO_SIMULATE) != ("G1", "G2", "G3", "G4"):
        argv.extend(("--case", *SCENES_TO_SIMULATE))
    argv.append("--viewer" if ENABLE_LIVE_VIEWER else "--headless")
    return argv


if __name__ == '__main__':
    main(_configured_argv(),default_scenario=EXPERIMENT_SCENARIO)
