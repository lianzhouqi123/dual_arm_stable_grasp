"""View the qualified static keyframe without a physical/control task."""
import time
import mujoco
import mujoco.viewer
from .scene import OUTPUT


def main():
    model = mujoco.MjModel.from_xml_path(str(OUTPUT/'scene_n3_triangle.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('qualified_grasp').id)
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, .35]
        viewer.cam.distance = 3.6
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        while viewer.is_running():
            viewer.sync()
            time.sleep(.02)


if __name__ == '__main__':
    main()
