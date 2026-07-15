from developsuit.utils.transform_utils import *

eul1 = np.array([0, -np.pi / 2, 0], dtype=np.float32)
mat1 = rotz(eul1[2]) @ roty(eul1[1]) @ rotx(eul1[0])
quat1 = mat2quat(mat1)
print(f"quat1:{quat1}")
print(f"eul1 return:{quat2eul(quat1)}")
