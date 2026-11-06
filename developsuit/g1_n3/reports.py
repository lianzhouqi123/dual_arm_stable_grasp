"""Chinese audit reports and plots generated from current qualification data."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from .scene import OUTPUT, names


def num(value):
    return f'{float(value):.6g}'


def vec(value):
    return '['+', '.join(num(v) for v in value)+']'


def table(headers, rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join(
        '| '+' | '.join(str(v) for v in row)+' |\n' for row in rows)


def make_figures(model, data, b, raw):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(font).exists():
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    figures = OUTPUT/'figures'; figures.mkdir(exist_ok=True)
    manifest = []
    def save(fig, filename, source):
        fig.tight_layout(); fig.savefig(figures/filename, dpi=180); plt.close(fig)
        manifest.append(dict(file='figures/'+filename, source=source))
    p = np.asarray(b['geometry']['points_world'])
    base = np.array([a['position_world'] for a in b['geometry']['base_positions']])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.add_patch(plt.Circle((0, 0), .25, color='steelblue', alpha=.2))
    ax.plot(*np.vstack((p, p[0]))[:, :2].T, 'ko-', label='真实圆柱侧面抓取点')
    for i in range(3):
        phi = b['config']['phi_rad'][i]
        yaw = b['config']['base_yaw_rad'][i]
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2],[-.2,-.2]])@rot.T+base[i,:2]
        ax.plot(*corners.T, color=f'C{i}')
        ax.arrow(*base[i,:2], .24*np.cos(yaw), .24*np.sin(yaw), width=.008, color=f'C{i}')
        ax.plot([base[i,0],p[i,0]], [base[i,1],p[i,1]], ':', color=f'C{i}')
        ax.text(*(base[i,:2]+.05), f'R{i+1}\nyaw={np.rad2deg(yaw):.0f}°')
        ax.text(*(p[i,:2]*1.3), f'g{i+1}\n60°', ha='center')
        middle = (p[i,:2]+p[(i+1)%3,:2])/2
        ax.text(*middle, f'{b["geometry"]["edges_m"][i]:.6f} m', ha='center')
        ax.arrow(*p[i,:2], .10*np.cos(phi), .10*np.sin(phi), color='darkred', width=.002)
    ax.scatter(*b['geometry']['com_world'][:2], marker='x', c='red', label='真实COM（偏心）')
    ax.set(aspect='equal', xlim=(-1.35,1.35), ylim=(-1.35,1.35), xlabel='世界 X / m', ylabel='世界 Y / m',
           title='G1-N3：实际FK基座与表面抓取三角形')
    ax.grid(alpha=.2); ax.legend(loc='lower right')
    save(fig, '01_top_layout.png', 'actual model body/site world coordinates; original base box footprints')
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection='3d')
    for i, tr in enumerate(b['transforms']):
        pt, r = np.asarray(tr['point_world']), np.asarray(tr['rotation_world_grasp'])
        ax.scatter(*pt, s=50, color=f'C{i}')
        for k, color in enumerate(['r','g','b']):
            ax.quiver(*pt, *r[:,k], length=.08, color=color)
        ax.text(*pt, f'g{i+1}')
    closed = np.vstack((p, p[0])); ax.plot(*closed.T, 'k--')
    ax.scatter(*b['geometry']['com_world'], c='red', marker='x')
    ax.set(xlabel='X/m',ylabel='Y/m',zlabel='Z/m',title='实际抓取site与工具坐标轴：x红/y绿/z蓝')
    save(fig, '03_grasp_frames.png', 'GRASP_SITE_TRANSFORMS.json; full rotations')
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].bar(np.arange(3)+1,[r['position_error_m']*1e3 for r in b['ik']]); axes[0].axhline(.5,c='r',ls='--')
    axes[0].set(title='抓取位置残差（阈值0.5mm）',xlabel='机器人',ylabel='mm',yscale='log')
    axes[1].bar(np.arange(3)+1,[r['orientation_error_deg'] for r in b['ik']]); axes[1].axhline(.1,c='r',ls='--')
    axes[1].set(title='SO(3)姿态残差（阈值0.1°）',xlabel='机器人',ylabel='deg',yscale='log')
    save(fig, '04_IK_errors.png', 'exact MJCF FK and SO(3) rotation-vector errors')
    fig, ax = plt.subplots(figsize=(8,4))
    for r in b['ik']:
        ax.plot(np.arange(6)+1,r['jacobian_scaled_singular_values'],'o-',label=f'R{r["robot"]}')
    ax.axhline(.01,c='r',ls='--'); ax.set(xlabel='奇异值编号',ylabel='归一化奇异值',title='单臂Jacobian：平移行除以0.25m')
    ax.legend(); ax.grid(alpha=.2)
    save(fig, '05_jacobian_singular_values.png', 'actual arm-only 6x6 world Jacobians')
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(np.arange(6)+1,b['math']['singular_values'],'o-',label='原始混合单位G')
    ax.plot(np.arange(6)+1,b['math']['scaled_singular_values'],'s-',label='0.25m尺度归一化G')
    ax.set(xlabel='奇异值编号',ylabel='奇异值',title='6×18抓取矩阵，秩6，kernel维数12'); ax.legend(); ax.grid(alpha=.2)
    save(fig, '06_grasp_singular_values.png', 'current actual contact geometry; normalized input/output spatial units')
    proj = b['projection']; keys=['idempotence','symmetry','GP','nullspace_residual','random_internal_residual','orthogonal_parts']
    fig, ax = plt.subplots(figsize=(10,4)); ax.bar(keys,[max(proj[k],1e-18) for k in keys]); ax.axhline(1e-10,c='r',ls='--')
    ax.set(yscale='log',ylabel='Frobenius残差',title='原Euclidean Internal定义的数值资格'); ax.tick_params(axis='x',rotation=15)
    save(fig, '07_internal_projection_residuals.png', 'INTERNAL_PROJECTION_TESTS.json')
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].bar(['e12','e23','e31'],b['geometry']['edges_m']); axes[0].set(ylabel='m',title='三条边长')
    axes[1].bar(['g1','g2','g3'],b['geometry']['angles_deg']); axes[1].axhline(60,c='r',ls='--'); axes[1].set(ylabel='deg',title='三个内角')
    save(fig, '08_triangle_edge_angles.png', 'actual object sites, not ideal points substituted for measured data')
    comparison = b['comparison']
    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    for key, label, color in [('n2_reference','原双臂：肘部朝上','k'),
                               ('n3_previous','三臂旧版：肘部朝下','C1'),
                               ('n3_adjusted','三臂新版：肘部朝上','C2')]:
        rr = comparison[key][0]
        coords = np.asarray(rr['joint_radial_vertical'])
        axes[0].plot(coords[:,0],coords[:,1], 'o-', color=color,label=label)
        axes[0].scatter(coords[2,0],coords[2,1],s=90,edgecolors=color,facecolors='none')
        axes[1].bar(label,rr['base_to_reference_horizontal_m'],color=color,alpha=.7)
    axes[0].axhline(.5,c='gray',ls='--',label='载荷参考高度')
    axes[0].set(xlabel='距载荷中心径向坐标/m',ylabel='世界Z/m',title='实际关节中心侧视：圆圈标出第3关节')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    axes[1].axhline(1.,c='r',ls='--'); axes[1].set(ylabel='基座到载荷中心水平距离/m',ylim=(0,1.15),title='恢复原双臂1.00m距离')
    axes[1].tick_params(axis='x',rotation=12)
    save(fig,'14_distance_posture_comparison.png','unchanged two-arm pregrasp IK, preserved v1 keyframe and adjusted v2 actual joint anchors')
    if raw is not None:
        fig, axes = plt.subplots(2,1,figsize=(9,6),sharex=True)
        for i in range(3):
            rr = [r for r in b['records'] if r['robot']==i+1]
            axes[0].plot(raw['time'],[r['position_error_m']*1e6 for r in rr],label=f'R{i+1}')
            axes[1].plot(raw['time'],[r['orientation_error_deg'] for r in rr],label=f'R{i+1}')
        axes[0].set(ylabel='位置误差 / μm',title='200ms理想支撑短窗：三处weld相对位姿'); axes[1].set(xlabel='t/s',ylabel='SO(3)误差 / deg')
        axes[0].legend(); save(fig, '09_weld_pose_errors.png', 'post-integration synchronized mj_forward; offline audit only')
        fig, axes = plt.subplots(2,1,figsize=(9,6),sharex=True)
        w = raw['physical_weld_wrenches']
        for i in range(3):
            axes[0].plot(raw['time'],np.linalg.norm(w[:,i,:3],axis=1),label=f'R{i+1}')
            axes[1].plot(raw['time'],np.linalg.norm(w[:,i,3:],axis=1),label=f'R{i+1}')
        axes[0].set(ylabel='N',title='离线物理weld反力：由J^T lambda在载荷自由度上反解'); axes[1].set(ylabel='N·m',xlabel='t/s'); axes[0].legend()
        save(fig, '10_weld_physical_reactions.png', 'mj_applyFT virtual-work map; raw equality multipliers not treated as torques')
        fig, axes = plt.subplots(1,2,figsize=(11,4))
        axes[0].step(raw['time'],raw['contact_counts'],where='post'); axes[0].set(xlabel='t/s',ylabel='实际接触点数量',title='运行时接触（基座地面接触）')
        cats = b['collision']['minimum_distances_m']
        axes[1].bar(list(cats),[max(0,v)*1000 for v in cats.values()]); axes[1].tick_params(axis='x',rotation=15)
        axes[1].set(ylabel='mm',title='网格审查最小距离或保守下界')
        save(fig, '11_contacts_collision_clearance.png', 'runtime contacts plus direct disabled-mesh-inclusive collision audit')
    # Actual MuJoCo screenshots, including tool frames and base headings.
    render_error = None
    try:
        from PIL import Image
        renderer = mujoco.Renderer(model,height=900,width=1200)
        for filename, az, el, dist, look in [
            ('02_mujoco_perspective.png',135,-30,3.6,[0,0,.35]),
            ('12_mujoco_overhead.png',90,-90,3.6,[0,0,.3]),
            ('15_mujoco_sideview.png',90,-5,1.85,[.55,0,.45]),
            ('13_mujoco_grasp_detail.png',55,-25,1.25,[.12,0,.5])]:
            camera=mujoco.MjvCamera(); camera.lookat[:]=look; camera.azimuth=az; camera.elevation=el; camera.distance=dist
            renderer.update_scene(data,camera=camera)
            for tr in b['transforms']:
                start=np.asarray(tr['point_world']); r=np.asarray(tr['rotation_world_grasp'])
                for axis in range(3):
                    color=np.r_[np.eye(3)[axis],1.]
                    g=renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),color)
                    mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.004,start,start+.07*r[:,axis])
                    renderer.scene.ngeom+=1
            Image.fromarray(renderer.render()).save(figures/filename)
            manifest.append(dict(file='figures/'+filename,source='actual MuJoCo 3.11 EGL scene rendering of qualified keyframe'))
        renderer.close()
    except Exception as exc:
        render_error=f'{type(exc).__name__}: {exc}'
    (OUTPUT/'PLOT_MANIFEST.json').write_text(json.dumps(dict(plots=manifest, rendering_error=render_error),ensure_ascii=False,indent=2)+'\n')


def write_reports(b):
    t, g, top, m, proj, pre = b['results']['thresholds'], b['geometry'], b['topology'], b['math'], b['projection'], b['preload']
    physical = b['physical']
    comparison = b['comparison']
    obs = b.get('observer')
    if obs is None:
        observer_summary = '新构型未执行物理积分，Observer校准复用仍未验证。'
    elif obs['reversed_moment_arms']:
        observer_summary = f"新版离线校验发现第{obs['reversed_moment_arms']}臂转矩反号，原site-weld校准仍属后续控制适配问题；正式Observer未修改。"
    else:
        observer_summary = '新版当前七个采样时刻的力/转矩校准均吻合；旧版第1臂转矩反号证据原样保留，跨姿态可移植性仍需后续验证，正式Observer未修改。'
    def write(filename, text):
        (OUTPUT/filename).write_text(text.strip()+'\n',encoding='utf-8')
    def code_ref(path, line=None):
        return f'[`{path}`](../../{path}'+(f'#L{line}' if line else '')+')'
    sources = '\n'.join([
        '- 正式场景：'+code_ref('developsuit/assets/robots/mobile_robot.xml')+'；RM65、独立平面基座、六自由度弹性mount与连杆夹爪均在该MJCF中。',
        '- 正式入口：'+code_ref('demo/demo_local_fullband_admittance_full_demo.py',136)+'。',
        '- 加载/预抓取/Primary/Observer工厂：'+code_ref('developsuit/runtime/local_fullband_plant.py',753)+'；原hold/align/close共8.5s，后启用两处weld。本轮未执行此流程。',
        '- 独立动力学：'+code_ref('developsuit/utils/pinocchio_dynamics.py')+'及'+code_ref('developsuit/controllers/rbf_v3.py',312)+'；按显式实例提取机器人，不含载荷。',
        '- F/T物理语义：'+code_ref('developsuit/utils/eef_contact_wrench_observer.py')+'，腕部测量需扣除distal惯性并搬运参考点，不能直接当作接触wrench。',
        '- 版本兼容：'+code_ref('developsuit/utils/mujoco_compat.py')+'；本轮复用实际MuJoCo 3.11全质量矩阵兼容接口。'])
    counts = table(['量','原n=2','新n=3'],[[k,num(top['n2'][k]),num(top['n3'][k])] for k in ['nq','nv','nu','nsensor','neq','total_mass_kg']])
    write('MODEL_TOPOLOGY_AUDIT.md', f'''# 三机器人模型拓扑与动力学审查

{sources}

{counts}

每台机器人质量为{num(top['robots'][0]['mass_kg'])} kg，含400kg平面基座、80kg弹性mount及{num(top['independent_nominal_dynamics'][0]['total_mass_kg'])}kg机械臂/夹爪。每台21个速度自由度：基座3 + mount6 + 主臂6 + 夹爪连杆6；10个motor：基座3 + 主臂6 + 夹爪驱动1。五个夹爪关节等式在每台内部约束连杆。载荷自由度为6（qpos为7），仅有一个载荷body。

三棵基座树的父节点均为world，body、joint、qpos、dof、actuator、sensor和distal索引互不交叠。质量/惯量/刚体变换/阻尼/摩擦/armature/刚度及actuator gear逐项与原第一机器人比较，最大差为0；原第二机器人参数也一致。三组腕部F/T分别绑定自己的eef_left_wrench，EEF均在相应base_gripper下，第三组sensor地址、维数、body和site见[完整映射](MODEL_BODY_SENSOR_ACTUATOR_MAP.json)。传感器结构正确不代表原Observer的所有姿态相关转矩校准可直接复用，详见离线适配审查。

weld关闭时，三对跨机器人广义质量块最大绝对元素为{vec([r['max_abs'] for r in top['unconstrained_cross_inertia']])}。这验证结构性独立性；启用共同载荷约束后的耦合属于预期闭链动力学。

载荷由原圆柱0.2kg及偏心附加块0.05kg构成，总质量0.25kg；body内COM={vec(top['payload']['com_body'])}m，主惯量={vec(top['payload']['principal_inertia'])}kg·m²，惯性坐标旋转四元数={vec(top['payload']['inertia_quat'])}。质量、惯量、几何均未改变；每个臂的名义模型未加入载荷。注意原控制器nominal inertia常量为(0.02,0.02,0.02)，并非上述真实编译惯量；本轮数学测试使用实际惯量并明确参考点，没有改动该控制器常量。

原MovingBasePinocchioArm可接受第三臂显式名称，三实例均成功构建，浮动名义模型nq=13、nv=12；相同关节状态下质量矩阵跨实例误差{num(top['nominal_mass_cross_instance_error'])}，重力向量误差{num(top['nominal_gravity_cross_instance_error'])}。其原有“夹爪按零位刚性合并”的名义近似保持原样，未宣称与活动夹爪的全MuJoCo动力学完全相同。

第三臂distal施加[0.1,0.2,0.3]N测试外力，三组腕部传感器变化范数为{vec(top['third_sensor_force_probe_response'])}；前两组为0，第三组非零。该静态forward探针不启用共同抓持，不运行控制器。

原XML默认步长为0.002s，正式加载器显式覆盖为0.001s。新场景采用正式加载器的0.001s；没有更改原XML或原加载器。求解器、碰撞材料与weld solref/solimp原值复用。
''')
    positions = table(['机器人','基座世界位置/m','base yaw/deg','物体系抓取点/m'],
                      [[i+1,vec(g['base_positions'][i]['position_world']),num(np.rad2deg(b['config']['base_yaw_rad'][i])),vec(g['points_object'][i])] for i in range(3)])
    firsts = [comparison[k][0] for k in ['n2_reference','n3_previous','n3_adjusted']]
    distance_table = table(['距离定义（水平）','原双臂/m','三臂旧版/m','三臂新版/m'],
                           [[label]+[num(r[key]) for r in firsts] for label,key in [
                               ('基座body原点→载荷中心','base_to_reference_horizontal_m'),
                               ('机械臂安装根部→载荷中心','arm_root_to_reference_horizontal_m'),
                               ('基座body原点→对应抓取site','base_to_grasp_horizontal_m'),
                               ('抓取site半径','grasp_radius_m')]])
    posture_table = table(['模型/臂','q2/deg','q3/deg','q4/deg','第3关节Z/m','第4关节Z/m','肘部高差/m','肘部朝上'],
                          [[f'{label}/R{r["robot"]}',num(r['q_deg'][1]),num(r['q_deg'][2]),num(r['q_deg'][3]),
                            num(r['joint3_world'][2]),num(r['joint4_world'][2]),num(r['elbow_rise_m']),r['elbow_up']]
                           for key,label in [('n2_reference','双臂'),('n3_previous','三臂旧'),('n3_adjusted','三臂新')]
                           for r in comparison[key]])
    write('DISTANCE_AND_POSTURE_COMPARISON_zh.md', f'''# 双臂与三臂距离、肘部朝向对比及调整

确认旧版三臂基座确实比原双臂离载荷中心远5cm：1.05m对1.00m。本版已将三台基座全部恢复为1.00m，并重新求解同一真实抓取面的肘部朝上分支。

{distance_table}

以上距离相对载荷body几何参考中心，取世界XY水平距离，不混用偏心COM或含高度差的三维欧氏距离。原双臂左右对称、三臂等角对称，各组每臂数值相同。旧版基座增加5cm，但原双臂抓取site半径0.22m、三臂真实表面site半径0.25m，因此基座到site仅增加2cm；恢复基座1.00m后该距离为0.75m，比原双臂0.78m小3cm。没有为匹配这一数值把site退回载荷内部。

{posture_table}

原双臂参考态使用正式_StandalonePregraspEnv及compute_eef_pose_action，沿用原seed=(0,−40,−120,0,70,0)°的解析IK分支选择，仅静态forward，没有运行8.5s预抓取或闭环；原双臂因此保留原解析IK约0.2mm残差，不用改动原模型来美化对比。三臂旧版直接读取v1场景的qualified_grasp keyframe，新版读取本次精确MJCF校正解。

旧版为提高最小Jacobian奇异值，选到了q3为正、肘部向下的另一组合法IK解。距离并非唯一原因；即使1.00m距离也同时存在朝上和朝下解。本版将“完整SE(3)合法→肘部朝上→接近原seed→Jacobian末级判别”固定为选择规则。另保留原Jacobian门槛，未降低限位、位姿或碰撞精度要求。

朝上使用实际关节中心定义：z(joint3)−max(z(joint2),z(joint4))>20mm；本版三臂约为{num(min(r['elbow_rise_m'] for r in comparison['n3_adjusted']))}m。新版第3关节高度约0.652m，原双臂约0.639m，均位于腕部上方。第4关节中心仍约0.500m，因为水平刚性抓取要求限制了腕部高度；这里“3、4关节向上”落实为两者之间的肘腕连杆从上方弯折，而不是机械地改变第4轴角度正负。

原双臂XML、控制器、机器人动力学、载荷几何/质量/惯量、weld材料和三角形抓取点不变；三臂v1全部结果保留。本版只改基座半径、IK分支规则和相应资格/可视化输出。全部静态门槛通过后，再执行冻结的200ms理想支撑小扰动验证，未运行完整控制任务。

当前默认预览入口：`conda run -n mujoco_warp_rl python -m developsuit.g1_n3.preview`。输出切换至v2_elbow_up，旧版数据位于[原v1报告](../g1_n3_triangle_grasp_model_qualification_v1/REPORT_zh.md)。可复核原始量见[DISTANCE_AND_POSTURE_COMPARISON.json](DISTANCE_AND_POSTURE_COMPARISON.json)。

![实际关节中心与距离对比](figures/14_distance_posture_comparison.png)
![新版实际MuJoCo构型](figures/02_mujoco_perspective.png)
![新版实际MuJoCo侧视](figures/15_mujoco_sideview.png)
''')
    write('TRIANGLE_GEOMETRY_REPORT.md', f'''# 真实圆柱表面正三角形抓取审查

原外形为半径0.25m、半高0.02m圆柱，并保留位于[0.1,0,0.04]m的0.04m边长附加块。选择侧面中高z=0，r=0.25m、方位0°/120°/240°的三个抓取参考点。它们严格位于原圆柱真实边界，不位于空中或内部。原双臂r=0.22m的site位于圆柱内部，不能直接旋转三份作为本次真实表面方案。

{positions}

世界载荷参考点={vec(g['reference_world'])}m，世界COM={vec(g['com_world'])}m，两者不重合。三边={vec(g['edges_m'])}m，三个角={vec(g['angles_deg'])}°。边长绝对差门槛{t['geometry_edge_abs_m']}m、角度误差门槛{t['geometry_angle_abs_deg']}°、表面误差{t['surface_abs_m']}m均在物理积分前冻结于[阈值文件](PREREGISTERED_THRESHOLDS.json)。

基座位置使用相对载荷参考点的水平半径{b['config']['base_radius_m']:.2f}m，与原双臂一致，较三臂旧版1.05m向内恢复5cm。基座body的z=0（方块中心在body的z=0.1m，底面接地），不是把pO的z直接复制给基座。yaw=phi+pi；420°等价于60°。arm_mount本体偏置[0.1,0,0.2]m一起旋转，已进入实际FK和IK。工具局部+z指向圆柱中心，局部+x向上，使两指沿上下方向闭合，夹持原薄盘上下表面；外法向为[cos(phi),sin(phi),0]。

在不改变抓取点和机器人参数的情况下，采用1.00m距离的肘部朝上分支。第3关节实际世界高度高于肩部/第4关节中较高者至少{num(min(r['elbow_rise_m'] for r in b['ik']))}m，且全部关节限位及Jacobian门槛通过。旧版按最小奇异值优先选择了肘部朝下分支；新版以位姿合法、几何肘部朝上、接近原预抓取seed为优先级，Jacobian作为门槛及末级判据。夹爪从原−0.4rad到真实首次接触角{num(b['config']['gripper_q_rad'])}rad，由原碰撞mesh到圆柱的距离零点直接求得。六个手指的最终间隙见[几何原始数据](TRIANGLE_GEOMETRY_DATA.json)，未加夹具、未增加刚体质量、未移动载荷碰撞面。

六维weld代表接触合力参考系，左右实际指垫接触分布在该参考点周围，并非一个物理微点能单独提供任意力矩。这里资格对应完整六维刚性抓取假设；首次接触无摩擦安全预载认证。无需更换圆柱或三角形载荷。

![真实FK俯视布局](figures/01_top_layout.png)
![实际抓取坐标轴](figures/03_grasp_frames.png)
''')
    iktable = table(['臂','位置误差/m','SO(3)误差/deg','最小关节余量/deg','归一化J最小奇异值'],
                    [[r['robot'],num(r['position_error_m']),num(r['orientation_error_deg']),num(np.rad2deg(r['joint_margin_rad'])),num(r['jacobian_scaled_sigma_min'])] for r in b['ik']])
    probetable=table(['静态探针','最大位置误差/m','最大姿态误差/deg','最小J奇异值','无非法穿透'],
                     [[p['probe'],num(p['max_position_error_m']),num(p['max_orientation_error_deg']),num(p['minimum_scaled_sigma']),p['no_illegal_penetration']] for p in b['reachprobes']])
    write('IK_AND_REACHABILITY_REPORT.md', f'''# 三臂完整SE(3)可达性

先用原rm65_analytical_ik_quat（TCP=0.3612m）生成分支，再用实际MJCF正运动学和SO(3)旋转向量进行有界数值校正。所有精确位姿候选中优先选择几何肘部朝上解，再选择接近原预抓取seed的分支。朝上由实际第3关节中心高于肩部和第4关节中心至少20mm定义，不只看角度正负；本版三臂均通过。没有比较欧拉角，也没有只对齐位置。候选与最终关节角保存在[IK_DETAILS](IK_DETAILS.json)及[初始位姿](INITIAL_ROBOT_POSES.json)。

预注册位置门槛0.5mm、姿态门槛0.1°、最小关节余量0.02rad；归一化J最小奇异值门槛0.01。J为每条主臂6关节的6×6世界Jacobian，平移行除以0.25m，转动行保持原值。

{iktable}

原编译MJCF的主臂joint没有启用range；本轮额外采用原XML注释及现有解析IK中的RM65限位[±178°,±130°,±135°,±178°,±128°,±360°]，并在有界求解中执行。没有为了通过而打开无限范围；未修改原joint参数。

{probetable}

30mm预接近点是径向外侧的临时运动学目标，不作为真实抓取面或weld site；提升50/100mm为整件载荷及其真实抓取site的静态可达性探针。各探针均重新检查三臂及载荷碰撞。它们不等同于动态路径、连续扫掠、8.5s预抓取或抬升控制实验。

![IK位置姿态误差](figures/04_IK_errors.png)
![Jacobian谱](figures/05_jacobian_singular_values.png)
''')
    write('GRASP_MATRIX_AND_INTERNAL_REPORT.md', f'''# 18维接触wrench与12维Physical Internal资格

约定：机器人作用在载荷上的wrench，统一世界坐标轴，单臂顺序[Fx,Fy,Fz,Tx,Ty,Tz]，各力矩关于对应圆柱侧面抓取参考点。物体wrench关于世界载荷参考点pO；真实COM偏置另行记录。Gi=[[I,0],[skew(pg_i−pO),I]]，G=[G1 G2 G3]。

G真实尺寸={m['shape']}，rank={m['rank']}，有限性={m['finite']}；ker(G)维数={proj['kernel_dimension']}，nullspace残差={num(proj['nullspace_residual'])}。随机直接力/力矩求和与G映射误差={num(m['direct_wrench_sum_error'])}。将参考点改到COM后，kernel投影差={num(m['COM_reference_kernel_invariance_error'])}。

传感器变换采用fW=RWS fS，tauC=RWS tauS+(pS−pC)×fW，另有机器人作用在载荷上的正负号。随机非平凡旋转及参考点搬运交叉验证误差={num(m['sensor_rotation_reference_shift_error'])}。原腕部F/T还包含distal动力学；本轮没有把原始读数直接当接触力，没有移植Observer反馈。第三臂传感器局部性另见拓扑报告。MuJoCo site-weld转动乘子还需专门校准。{observer_summary} 本轮物理wrench真值统一由Jᵀlambda的虚功映射求得。

原始G奇异值={vec(m['singular_values'])}。条件诊断选L=0.25m，输出力矩除L、输入接触力矩以L乘无量纲分量，即Gbar=diag(I,I/L)·G·blockdiag(diag(I,L I))。Gbar奇异值={vec(m['scaled_singular_values'])}，条件数={num(m['scaled_condition'])}。这只是空间尺度归一化代数诊断，不能代表闭链控制性能。

正式Internal沿用未经加权的Euclidean正交定义PI=I−Gᵀsolve(GGᵀ,G)。用稳定线性求解，无显式逆。投影幂等残差={num(proj['idempotence'])}，对称残差={num(proj['symmetry'])}，GPI={num(proj['GP'])}，投影正交部分={num(proj['orthogonal_parts'])}，512组随机wrench的G·FI残差={num(proj['random_internal_residual'])}。没有将尺度归一化矩阵或新的加权定义用于正式内力分解。

原Primary实际用两臂pinv最小范数静载分配，没有找到任务所列“冻结Q分配”路径。本轮独立数学测试取三个合法SPD Q_i=I6及epsilon={m['epsilon']}，实现所给三臂A公式，A真实尺寸18×6。136个已知输入（六轴基、一次物体重力、一次惯性及128个随机wrench）最大绝对重构误差={num(m['allocation_reconstruction_max_abs'])}，最大相对误差={num(m['allocation_reconstruction_max_relative'])}；epsilon=0时重构矩阵误差={num(m['allocation_zero_epsilon_error'])}。偏差满足GA=I−epsilon·solve(S+epsilon I,I)，该等式误差={num(m['allocation_epsilon_bias_identity_error'])}。这不是原Primary的三臂运行结果。

真实载荷重力补偿只计算一次，关于pO为{vec(m['gravity_compensation_once'])}（N,N·m），非零My来自偏心COM；惯性输入也使用一次真实载荷质量和关于COM的惯量，再搬运到pO。没有三份载荷补偿。

测试径向预载f0={pre['test_f0_n']}N，fi=−f0[cos(phi),sin(phi),0]，各点局部力矩取0。净合力={vec(pre['net_force'])}N；关于pO完整物体wrench={vec(pre['object_wrench_about_reference'])}，关于真实COM={vec(pre['object_wrench_about_com'])}；完整GFI范数={num(pre['zero_wrench_norm'])}。径向作用线经过几何中心，且合力为0，故偏心COM不产生净转矩。该1N仅为数学测试尺度，不认证最低安全摩擦预载。

原始矩阵、null basis、投影、分配矩阵及随机输入见[GRASP_MATH_RAW.npz](GRASP_MATH_RAW.npz)。

![G谱](figures/06_grasp_singular_values.png)
![投影残差](figures/07_internal_projection_residuals.png)
''')
    if physical:
        weldtext=f'''# 三处weld与极短物理资格

三个weld分别将本臂end_effector_left[_2/_3]与grasp_on_object_1/2/3连接。compiled eq_objtype为site；site/body ID和原参数逐项核对见[WELD_CONFIGURATION](WELD_CONFIGURATION.json)。没有重复定义或以初始relpose强拉末端。三处solref=(0.0158113883008419,1)、solimp=(0.98,0.995,0.001)、torquescale=1，均与原模型相同。

激活前：三臂完整位姿已满足0.5mm/0.1°，qvel=0、相对速度=0；五个夹爪连杆等式也先满足。三处均在检查通过后同一时刻激活；预期位置/姿态修正量即IK残差，处于浮点精度范围。

预注册短窗0.200s，步长0.001s，实际{physical['steps']}步。实际重力保持[0,0,−9.81]。为避免自由下落，显式施加恒定理想广义支撑q_support=qfrc_bias(q0,0)−qfrc_passive(q0,0)，包括原mount弹簧的平衡支撑；仅初始计算一次，此后保持常量，不是轨迹反馈，也没有更改重力或关节参数。载荷自由度只在一个支撑向量中出现一次。地面仍保持碰撞；原中心支撑台顶z=0.4m、载荷底z=0.48m，存在80mm空隙，不把台子虚构成实际承重。本测试的支撑是外部理想实验夹具，而非机器人静态承重认证。

前10ms在载荷真实COM施加世界+X的0.1N已知扰动，总冲量0.001N·s。ctrl全程为0；不运行Primary、RBF更新、Observer反馈或导纳/R1。支撑、qpos/qvel、传感器、每步约束乘子与物理weld反力均保存在[原始数据](SHORT_PHYSICS_RAW.npz)。

三处各6行，共{physical['weld_jacobian_initial']['rows']}行；稀疏efc_J实际解码后的初始秩={physical['weld_jacobian_initial']['rank']}、终态秩={physical['weld_jacobian_final']['rank']}。初始原始混合单位J条件数={num(physical['weld_jacobian_initial']['raw_mixed_unit_condition'])}，只作同一模型内数值诊断，不作跨量纲性能指标。

最大相对位置误差={num(physical['max_position_error_m'])}m，SO(3)姿态误差={num(physical['max_orientation_error_deg'])}°，最大efc_pos={num(physical['max_efc_pos'])}。最大单点物理weld反力={num(physical['max_force_n'])}N、力矩={num(physical['max_torque_nm'])}N·m；最大广义速度分量={num(physical['max_qvel'])}。求解器警告={physical['warnings']}，最大迭代数={physical['max_solver_iterations']}，所有状态和传感器有限。

物理反力通过每组Jwᵀlambda在载荷自由度上的广义力，使用mj_applyFT的6维虚功映射在实际接触参考点反解。没有将转动weld约束乘子直接当成N·m；weld真值只用于离线资格审计。

![三处weld误差](figures/09_weld_pose_errors.png)
![离线物理反力](figures/10_weld_physical_reactions.png)
'''
    else:
        weldtext='# 三处weld资格\n\n静态门槛未全通过或明确选择static-only，未执行物理积分，不能认证G5。'
    write('THREE_WELD_CONSTRAINT_REPORT.md',weldtext)
    col=b['collision']
    write('COLLISION_AUDIT.md', f'''# 碰撞和真实接触审查

原碰撞规则原样保留，第三机器人仅等价增加三对exclude：arm_base_link_left_3/Link1_left_3，以及左右Support_Link与对应2_Link。原因是原模型已有固定邻接/连杆机构过滤；没有新增跨机器人或机器人—载荷排除。完整新增排除和所有继承过滤对见[原始审查](COLLISION_RESULTS.json)。

原Link1–3等mesh只作视觉、contype/conaffinity为0，不能依靠运行时ncon=0确认无穿透。本轮另对所有代表性机器人碰撞形状及原禁用mesh做直接convex距离查询（同一几何的visual/collision副本只选一个）；同body、直接父子装配和原explicit linkage excludes按原物理语义过滤。未关闭全部碰撞，也未改任何contype/conaffinity。

三对机器人全部主臂、基座、夹爪均被审查；最小距离或保守下界为：{col['minimum_distances_m']}（m）。非邻接自体约2nm的微小数值负值低于预注册0.5mm非法穿透门槛。非法穿透数量={len(col['illegal_penetrations'])}；六个指垫与载荷的初始几何间隙接近0，首次相切，没有强制压入。初始运行时接触通常仅报告12个基座—地面接触；数学相切指垫可不生成求解器接触行，不将“0间隙”伪称“已承载摩擦力”。

MuJoCo3.11对某些远距离不等尺寸box查询观察到标量距离与witness端点不一致；审计核对两者，对包围球已分离的形状使用严格正的包围球间隙下界，不把错误的0读数当接触，也不据此放过穿透。每一对的distance_method、几何ID和包围球界均记录在JSON。此项只处理诊断输出，不改模型几何或碰撞引擎。

200ms扰动后再次审查所有mesh及运行时接触，见[终态数据](COLLISION_FINAL.json)。本阶段不包含连续扫掠、完整预抓取轨迹或真实摩擦抓取稳定性认证。结论针对原MJCF的convex mesh碰撞代理及明确过滤规则。

![实际接触与距离](figures/11_contacts_collision_clearance.png)
''')
    cats=table(['组件','分类','审查结论'],[[c['component'],c['classification'],c['finding']] for c in b['adaptation']['categories']])
    evidence='\n'.join(f'- {code_ref(e["file"],e["line"])}：`{e["text"].replace("`", "")}`' for e in b['adaptation']['source_evidence'])
    obs=b.get('observer')
    observer_text=(f'''## 离线实测的Observer复用缺陷

在0/1/5/10/20/100/200ms七个记录时刻，只重建mj_forward，不追加物理积分、不反馈控制。用当前实际distal惯性补偿隔离原名义夹爪近似，再调用原estimate_eef_contact_wrench_world与原site_weld_torque_multiplier_to_physical_map_world，和Jᵀlambda虚功反解的物理接触wrench比较。

三臂最大力误差={vec(obs['force_max_errors_n'])}N；最大转矩误差={vec(obs['moment_max_errors_nm'])}N·m。{observer_summary} 不能只凭本次姿态将原site-weld转矩校准列为跨姿态MODEL-READY。旧版姿态相关符号问题的具体根因保持UNVERIFIED；本轮没有修改正式内核，也没有在正式Observer中增加按臂硬编码符号。原始每时刻传感器/估计/真值见[OFFLINE_OBSERVER_PORTABILITY_AUDIT.json](OFFLINE_OBSERVER_PORTABILITY_AUDIT.json)。

这属于后续Observer姿态/符号校准适配，不是第三传感器误连或模型weld错误；已正确处理的离线物理wrench、G、Internal和闭链模型资格不使用该错误校准。下一阶段必须先解决并验证再进入Observer反馈闭环。
''' if obs else '未执行物理积分，Observer姿态/符号复用仍未验证。')
    write('N3_CONTROLLER_ADAPTATION_AUDIT.md',f'''# 正式控制器N3接口只读审查

{cats}

本轮仅调整独立N3场景的基座距离与IK分支，并重新生成资格审查；下列正式源码均未编辑。单机器人本地导纳的6维物理状态不因n=3变成18维；系统堆叠wrench需18维、Internal kernel需12维。100Hz频率可以保持，但多邻居缓存、发送者注册和三方R1一致性必须另行设计，不能把单peer条件复制两次称为协议完成。

当前正式demo明确不包含LF协同控制，因此common_centered_eef_admittance_v1中的双臂基变换属于仓库相关路径审计，不能误称所有代码均由本次正式HF路径执行。只读检查无法认证三臂执行时序、稳定性和容错。

{observer_text}

## 可复核源行证据

{evidence}
''')
    tests=table(['测试','结果','门槛'],[[r['name'],'PASS' if r['pass_'] else 'FAIL',r['gate']] for r in b['results']['tests']])
    write('TEST_RESULTS.md',f'# G1-N3预注册资格检查\n\n分类：**{b["results"]["status"]}**\n\n{tests}\n原始证据及冻结阈值见[QUALIFICATION_TESTS.json](QUALIFICATION_TESTS.json)。独立可重跑unittest结果见[UNITTEST_RESULTS.txt](UNITTEST_RESULTS.txt)。')
    answers=[
        '支持。原圆柱侧面r=0.25m、z=0的0°/120°/240°三点，配合上下指垫抓持，实际SE(3)均可达。',
        '不需要。原圆柱、附加块、0.25kg总质量、偏心COM和真实惯量全部保留。抓取参考点从原内部r=0.22m移到真实边界r=0.25m，这是抓取几何变化，必须在后续n=2/n=3比较中列为因素。',
        '可以。基座水平半径1.00m，已与原双臂一致，三棵独立树，朝内yaw=180°/300°/420°，无新增机器人间非法碰撞。',
        '可以。三臂同时满足严格SE(3)阈值；30mm径向预接近和100mm静态抬升探针也通过。',
        '正确。工具+z向内、+x向上、外法向径向向外；夹爪连杆闭合状态由真实碰撞表面首次相切求得。',
        '是。每台21个独立速度坐标，关闭weld时跨机器人质量块为0。载荷仅通过三处抓持建立耦合。',
        '正确。第三组10个motor、7个sensor及EEF/distal映射独立；第三distal外力探针仅改变第三组F/T。',
        '未发现。激活前SO(3)及位置残差为浮点量级，相对速度为0；原site-weld参数保持不变。',
        '本次200ms理想支撑小扰动测试未发现数值约束问题；实际18行Jacobian秩为18，无warning。这不是承载闭环或长时稳定性证明。',
        '是。G为6×18，按实际接触点和世界参考点构建。',
        '是。rank(G)=6，kernel维数12；随机nullspace、幂等、正交及对称检验通过。',
        f'可以。合法SPD测试Q与epsilon=1e-10下最大相对重构误差{num(m["allocation_reconstruction_max_relative"])}，正则化偏差已实测；未声称原Primary已适配。',
        '满足。f0=1N测试径向预载在几何参考点和真实COM处完整净wrench均近零；不认证摩擦安全最小预载。',
        '在所选构型未发现新增碰撞或Jacobian奇异问题；原有机械连杆排除与convex代理局限明确保留。',
        'rbf_v3中的双臂G/估计器、SQRT2公共/相对误差、两臂静载pinv分配、两臂扭矩执行和两套冻结RBF配置仍需后续适配。',
        'NominalWrenchEstimator的固定两组F/T、EEF、weld、distal索引及输出(2,6)需适配。'+observer_summary,
        '单实例六维本地HF状态与数值核可以按机器人独立实例化；完整残差来源、参考组合、RBF配置和执行管线仍需适配和验证，M/D/K不在本轮变更。',
        'R1只接收own/peer，peer=1-arm，双方ready/epoch及单邻居恢复；COMM100限制sender=0/1且两缓存。原EEF包13个float64、136B wire，资格包24B；N3拓扑与三方一致性另行审查。',
        '场景层：几何、IK、独立索引、传感器、weld、碰撞与18维数学，本轮已独立实现。控制层：Primary、Observer执行、导纳管线、R1、通信及日志泛化，保持原文件未改。',
        ('通过G1–G7，具备进入下一阶段“三臂控制接口适配及短闭环预注册”的模型资格；三臂闭环控制本身尚无资格结论。后续先完成控制器适配，不能直接把双臂入口换XML运行。' if all(b['results']['gates'].values()) else '未满足全部模型门槛，当前不得进入三臂闭环；失败证据见资格测试JSON。')]
    qs=['原载荷是否支持真实正三角形抓取？','是否要修改载荷？','基座能否无碰撞布置？','三臂能否同时到达？','EEF与法向是否正确？','自由度是否独立？','第三传感器与actuator是否正确？','weld初始是否不兼容？','weld是否导致数值问题？','G是否6×18？','kernel是否12维？','Common能否重构？','径向预载是否零净wrench？','是否有第三臂碰撞或奇异问题？','Primary哪些仍固定双臂？','Observer哪些需适配？','本地导纳能否复制实例？','R1/100Hz哪些是双臂假设？','场景与控制适配如何区分？','是否具备进入下一阶段资格？']
    qa='\n\n'.join(f'{i+1}. **{q}** {a}' for i,(q,a) in enumerate(zip(qs,answers)))
    gate_table=table(['门槛','结论'],[[k,'PASS' if v else 'FAIL'] for k,v in b['results']['gates'].items()])
    summary_physics=(f'实际200ms积分中最大抓取位置误差{num(physical["max_position_error_m"]*1e6)}μm、姿态误差{num(physical["max_orientation_error_deg"])}°，最大物理weld反力{num(physical["max_force_n"])}N，无solver warning。' if physical else '本轮未执行物理积分，G5未认证。')
    write('REPORT_zh.md',f'''# G1-N3：三移动基座正三角形协作抓持建模与基础资格验证

**本轮结论：{b['results']['status']}。** 报告日期为{b['manifest']['date_time']}，环境mujoco_warp_rl，MuJoCo {mujoco.__version__}。三台独立移动RM65基座在原圆柱真实表面建立三个一致的六维抓取参考系，未改变载荷和单机器人惯性参数。{summary_physics}

本版已按用户要求将基座水平半径从1.05m恢复为与双臂一致的1.00m，并将三条臂改为肘部朝上分支。原双臂与三臂旧版结果保持原样，详见[距离与构型对比](DISTANCE_AND_POSTURE_COMPARISON_zh.md)。

{gate_table}

本结论限定为模型及理想支撑短窗资格。没有移植三臂Primary、Observer运行接口、HF导纳或R1协议；没有运行36秒闭环。首次相切夹爪并不等于已认证摩擦抓取能力，短窗外部理想支撑并不等于机器人已能自主承重。

{observer_summary} 本轮物理wrench/Grasp/Internal使用独立虚功映射，Observer反馈适配不在本次范围内。

## 可追溯来源与公平性

{sources}

原载荷外形、0.25kg质量、偏心COM与惯量完整保留；每台机器人均复制原物理参数。新抓取点由原内部半径0.22m改到真实侧面0.25m，工具使用适合薄盘边缘的上下夹持姿态，基座布置/初始关节/夹爪首次接触角也不同；后续比较不能把这些几何/初始化因素全部归因于机器人数量。Formal Internal保持Euclidean物理接触wrench投影定义：双臂输入12维、kernel6维；三臂输入18维、kernel12维。物体级动力学仅计算一次。

原XML默认dt=0.002s，正式入口在加载后设置dt=0.001s；本轮采用后者，均在manifest记录。原Primary的nominal inertia参数与真实MJCF惯量差异也原样保留，没有为本轮修改控制器。

## 关键结果

{positions}

三边{vec(g['edges_m'])}m，内角{vec(g['angles_deg'])}°。原圆柱与附加块无几何变化，无新增夹具；三机器人间最小审查距离/下界约{num(b['collision']['minimum_distances_m']['inter_robot'])}m。完整IK与姿态、关节余量、Jacobian通过。Grasp rank=6，kernel=12；尺度L=0.25m后条件数={num(m['scaled_condition'])}。Common分配最大相对重构误差={num(m['allocation_reconstruction_max_relative'])}，径向测试预载净wrench范数={num(pre['zero_wrench_norm'])}。

{counts}

受保护文件{b['manifest']['protected_file_count']}个均通过SHA-256前后比较；新代码仅在developsuit/g1_n3/，新产物仅在本目录。未编辑原正式/历史实现。

完整初始哈希快照原样保留。校验期间观察到两个无关Caccavale P7-C7代码/审计文件出现并行变更，本任务未写入或回退它们；具体路径、前后哈希与范围说明见[PROTECTION_SCOPE_EXCEPTIONS.json](PROTECTION_SCOPE_EXCEPTIONS.json)，完整差异保留在保护审计JSON，未计为本次N3依赖文件的变更。原双臂、正式控制器与N3 v1全部结果仍受保护并保持一致。

## 用户要求的20项明确回答

{qa}

## 报告与原始证据

- [拓扑与动力学](MODEL_TOPOLOGY_AUDIT.md)、[几何](TRIANGLE_GEOMETRY_REPORT.md)、[IK与可达性](IK_AND_REACHABILITY_REPORT.md)
- [Grasp与Internal](GRASP_MATRIX_AND_INTERNAL_REPORT.md)、[weld短窗](THREE_WELD_CONSTRAINT_REPORT.md)、[碰撞](COLLISION_AUDIT.md)
- [控制器只读适配审查](N3_CONTROLLER_ADAPTATION_AUDIT.md)、[测试检查](TEST_RESULTS.md)、[下一阶段决策](NEXT_STAGE_DECISION.md)
- [复现方法](REPRODUCE.md)、[实验manifest](EXPERIMENT_MANIFEST.json)、[受保护哈希](PROTECTED_FILES_HASHES.json)

![实际MuJoCo三维场景](figures/02_mujoco_perspective.png)
![实际MuJoCo俯视场景](figures/12_mujoco_overhead.png)
![边缘抓取细节](figures/13_mujoco_grasp_detail.png)
''')
    write('NEXT_STAGE_DECISION.md',f'''# 下一阶段决策

本轮分类：**{b['results']['status']}**。

{gate_table}

本轮结束后停止。模型通过时，后续可在另行授权阶段进行三臂控制接口适配及短闭环预注册；本轮不自动运行。应先实现N维Primary/载荷估计与分配、三组Observer运行接口、独立本地导纳实例执行、三方R1接管协议及COMM100拓扑/缓存，再开展限定时长、支撑退出过程明确的闭环资格。失败时应先解决相应模型门槛，不能用控制增益、质量、weld刚度或放宽阈值修饰结果。

Observer后续要求：{observer_summary} 仍须完成跨姿态验证；不得按臂加符号补丁就宣称完成。

尚未认证：自主承载、摩擦最低安全预载、连续预抓取路径、去除理想支撑后的动态抓持、三方同步容错和长时闭环稳定性。后续n=2/n=3公平对比要显式控制抓取半径/工具姿态/初始构型等因素，并按臂分别报告Internal force/moment RMS、关节力矩RMS和torque-rate RMS，再提供每臂归一化汇总。
''')
    write('REPRODUCE.md','''# 复现

在仓库根目录使用用户指定的现有环境：

当前默认输出为results/g1_n3_triangle_grasp_model_qualification_v2_elbow_up/，基座半径1.00m、三臂肘部朝上。v1旧输出保持不变，调整前N3源码快照位于本目录source_before_adjustment/。独立对比数据和图见DISTANCE_AND_POSTURE_COMPARISON_zh.md。

```bash
conda run -n mujoco_warp_rl python -m developsuit.g1_n3.run
conda run -n mujoco_warp_rl python -m unittest developsuit.g1_n3.test_qualification -v
```

第一条命令仅在全部静态门槛通过后执行200步、0.200s支撑物理验证，随后重新生成本目录数据、图表和中文报告；不会调用36秒控制任务。它保留原始PROTECTED_FILES_HASHES.before和PREREGISTERED_THRESHOLDS，运行前后检查哈希。不能删除或重新基线化这两个审计文件以掩盖变更。

`--static-only`可显式禁止积分，此时G5应标为未认证而非PASS。已有正式物理结果需要保留时，先复制本输出目录，因为复现会覆盖本实验自身的输出。

查看场景（静态，不积分）：

```bash
conda run -n mujoco_warp_rl python -m developsuit.g1_n3.preview
```

XML为scene_n3_triangle.xml，包含qualified_grasp keyframe；直接加载后必须mj_resetDataKeyframe(model,data,0)，否则MJCF默认零位会把基座广义坐标置零。weld默认关闭，资格脚本仅在预对齐检查通过后激活。INITIAL_STATE.npz包含同一抓取初始化。meshdir指向本仓库原模型mesh的绝对路径，在另一目录复现时运行生成器重新解析，不手工覆盖原XML。

运行时版本以EXPERIMENT_MANIFEST.json为准；当前使用MuJoCo3.11、NumPy2.4.6、SciPy1.17.1、Pinocchio4.1.0。复用mujoco_compat的质量矩阵兼容层。EGL渲染真实MuJoCo图像；所有图像来源列在PLOT_MANIFEST.json。生成的原始NPZ无历史轨迹依赖。

SHORT_PHYSICS_RAW包含常量广义支撑、每步qpos/qvel、传感器、weld物理wrench和原始乘子；J矩阵保留初末两帧。WELD_CONSTRAINT_METRICS.csv包含603条同步物理时刻记录（201时刻×3weld）。GRASP_MATH_RAW.npz保留G、P、null basis、分配与全部随机输入。

本次调整前的保护清单覆盖当前原源码、XML、mesh、配置、fig和历史results文件（包含三臂v1全部结果），排除获授权修改的g1_n3源码、本v2输出、bytecode与zip副本。调整前g1_n3源码单独保留快照与哈希。原双臂、历史模型和控制器均不被本次修改。复现时源码和场景摘要可与manifest交叉核对。

两个无关P7-C7文件的并行变更单独记录于PROTECTION_SCOPE_EXCEPTIONS.json；原before哈希未重置，完整检测差异保留在PROTECTED_FILES_HASHES.json。该例外不适用于双臂依赖、正式控制器或N3 v1历史产物。
''')
