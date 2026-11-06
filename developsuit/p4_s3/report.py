"""Produce Chinese deliverables from executed results; never infer a run passed."""
from __future__ import annotations
from dataclasses import fields
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from developsuit.p4_s3.qualify import ROOT,OUT,_write
from developsuit.runtime import local_fullband_plant as f
from developsuit.controllers.rbf_v3 import grasp_blocks_from_points
from developsuit.utils.eef_contact_wrench_observer import LocalMeasurementPacket


def load(name):return json.loads((OUT/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rms(x,axis=None):return np.sqrt(np.mean(np.asarray(x)**2,axis=axis))
def fmt(x):return f'{float(x):.6g}'


def offline_internal(raw,accuracy):
    source=Path(accuracy['source'])
    z=np.load(source);poses=z['qpos']
    m=f.LocalMeasurementAdapter(f.XML_DEFAULT).model
    # Only OFFLINE geometry, recovered from frozen states via kinematics.
    import mujoco
    d=mujoco.MjData(m);obj=m.body(f.OBJECT_BODY).id
    sites=[m.site(n).id for n in f.EEF_SITES]
    weight=4.523821833545546
    output={};values={}
    for name,(start,end) in accuracy['windows'].items():
        G=[];P=[]
        for index in range(start,end):
            d.qpos[:]=poses[index];mujoco.mj_kinematics(m,d)
            rotation=d.xmat[obj].reshape(3,3)
            points=(rotation.T@(d.site_xpos[sites]-d.xipos[obj]).T).T
            grasp=np.hstack(grasp_blocks_from_points(np.zeros(3),points))
            projector=np.eye(12)-np.linalg.pinv(grasp)@grasp
            G.append(grasp);P.append(projector)
        G=np.array(G);P=np.array(P)
        metrics={}
        # World wrenches -> actual payload body axes, same EEF references.
        for group in ('A0','A1','A2','truth'):
            if name+'_'+group not in raw:continue
            contact=[]
            for index,wrench in enumerate(raw[name+'_'+group]):
                d.qpos[:]=poses[start+index];mujoco.mj_kinematics(m,d)
                rot=d.xmat[obj].reshape(3,3)
                contact.append(np.c_[wrench[:,:3]@rot,wrench[:,3:]@rot].reshape(12))
            contact=np.array(contact)
            internal=np.einsum('nij,nj->ni',P,contact)
            common=np.einsum('nij,nj->ni',G,contact)
            split=internal.reshape(-1,2,6)
            force2=np.sum(split[:,:,:3]**2,axis=(1,2));moment2=np.sum(split[:,:,3:]**2,axis=(1,2))
            metrics[group]=dict(force_RMS_N=float(np.sqrt(force2.mean())),moment_RMS_Nm=float(np.sqrt(moment2.mean())),
                JI=float(.5*.001*np.sum(force2+weight**2*moment2)),common_axis_RMS=rms(common,axis=0),
                internal_dimension=12,grasp_null_closure_peak=float(np.max(abs(np.einsum('nij,nj->ni',G,internal)))))
            values[name+'_'+group+'_F_I_12D']=internal
            values[name+'_'+group+'_Common_6D']=common
        output[name]=metrics
        values[name+'_G']=G;values[name+'_P_I']=P
    np.savez_compressed(OUT/'OFFLINE_INTERNAL_COMMON_12D.npz',**values)
    _write(OUT/'OFFLINE_INTERNAL_COMMON_METRICS.json',dict(
        scope='Stage A frozen windows only, no applied B0/B1 comparison',
        weight_moment_to_force_per_m=weight,definition='P_I=I-G^+G in payload axes, original project weighting; JI=0.5*dt*sum(||FI_force||^2+w^2||FI_moment||^2)',groups=output))
    return output


def main():
    a=load('STAGE_A_ACCURACY.json');b=load('CONTROL_CHAIN_FIREWALL.json')
    o=load('OBSERVER_INFORMATION_ISOLATION.json');c=load('PHYSICAL_CONTRACT_CHECKS.json')
    timeline=load('MEASUREMENT_TIMELINE.json');coupling=load('PHYSICAL_COUPLING_SEPARATE_PROBE.json')
    raw=np.load(OUT/'STAGE_A_FROZEN_RAW.npz')
    internal=offline_internal(raw,a)
    comm=b['strict_full_control_chain_passed'] and o['strict_comm100_observer_passed']
    selected=a['selected']
    classification='P4S3-COMMUNICATION-LEAKAGE' if not comm else 'P4S3-MEASUREMENT-FAIL' if selected is None or not c['passed'] else 'PENDING_SHORT_CLOSED_LOOP'
    reason='Stage A: A1 causal reconstruction fails static/Circle accuracy; A2 and historical A0 fail Circle Tx 3% nRMSE. No denominator or threshold change. Stages C/D forbidden until A passes.'
    status=dict(classification=classification,observer_information_isolation=o['strict_comm100_observer_passed'],
        full_control_chain_isolation=b['strict_full_control_chain_passed'],physical_contracts=c['passed'],
        stage_A_passed=a['passed'],selected_observer=selected,acceleration_source=f.LOCAL_ACCELERATION_SOURCE,
        short_closed_loop='NOT_RUN',matched_36s='NOT_RUN',reason=reason,
        physical_work_executed=dict(pregrasp_steps=8500,active_fixture_steps=1,physical_coupling_probe_steps=4,
            dry_controller_branches=28,dry_branch_physical_steps=0,stage_A_frozen_samples=1250,stage_A_physical_steps=0),
        production_candidate='packet-only sensor proxy implementation, NOT qualified for hardware deployment or 36s validation')
    _write(OUT/'QUALIFICATION_STATUS.json',status)
    _write(OUT/'NOT_RUN.json',dict(
        Stage_C_short_windows=dict(status='NOT_RUN',reason='Stage A accuracy gate failed; fixture tick and 1ms physical coupling probes are not Stage C'),
        Stage_D_B0_NONCOMPLIANT=dict(status='NOT_RUN',reason='Matched experiment gate not reached; historical trajectory is offline accuracy input only'),
        Stage_D_B1=dict(status='NOT_RUN',reason='A1/A2 not physically qualified'),
        matched_performance_regression=dict(status='NOT_RUN',reason='No new continuous 36s B0/B1 experiments'),
        closed_loop_safety_and_runtime=dict(status='NOT_RUN',reason='No Stage C/D run; Stage B timing is explicitly fixture-only'),
        hardware_sensor_noise_and_delay=dict(status='NOT_RUN',reason='No hardware/noisy IMU signals provided; exact simulator proxy does not establish hardware noise robustness')))
    adapter=f.LocalMeasurementAdapter(f.XML_DEFAULT)
    schema={
      'arm':'固定所属臂 0/1；构造后验证 distal body_ids 归属',
      'timestamp':'采样时刻 t；Euler 完成 t→t+1ms 积分后读出的 F/T/cacc/位姿对应 t',
      'sample_available_time':'该物理步已完成、测量可用的时刻 t+1ms；不能早于 timestamp',
      'sensor_wrench':'本臂腕 F/T sensordata，传感器坐标系 [force,moment]，参考点 sensor site',
      'sensor_position_world':'本臂腕 F/T 参考点世界位置；本臂 FK/定位通道',
      'sensor_rotation_world':'本臂腕 F/T 坐标系到 world 的旋转',
      'eef_position_world':'本臂 EEF world 位置，完整 wrench transport 的目标点',
      'eef_rotation_world':'本臂 EEF world 姿态；既有 site-weld 转矩校准使用的本地量',
      'weld_torque_scale':'固定公共标定参数 eq_data[...,10]；不读约束反力或动态 eq 乘子',
      'body_ids':'仅本臂完整 distal subtree 的固定 body 标识；含腕后夹爪、全部手指构件',
      'body_positions_world':'本臂各 distal 刚体 COM 的世界位置 xipos，非 body origin',
      'body_rotations_world':'本臂各刚体主惯量坐标系到 world 的 ximat，非简单 xmat',
      'body_velocities_world':'本臂各 COM 的 world [omega,v_COM]，mj_objectVelocity；局部 FK/编码器可重构',
      'body_accelerations_world':'LOCAL_ACCELERATION_SENSOR_PROXY：本臂各 COM 的 world [alpha,a_COM-g]，mj_objectAcceleration；额外传感假设',
      'joint_position':'本臂六主动关节 q，保存积分前同一采样时刻的值',
      'joint_velocity':'本臂六主动关节 dq，同上',
      'joint_acceleration_causal':'六主动关节 dq 的 1ms 后向差分；首样本置零；参考审计字段，A2 不使用',
      'base_pose_world':'本臂 arm root 原点 world [position,quaternion wxyz]，定位/姿态通道',
      'base_twist_world':'本臂 arm root 原点 world [linear,angular]；由 COM twist 正确搬运至原点',
      'base_acceleration_causal':'同为 world 的 root twist 后向差分 [linear acceleration,alpha]；首样本零；A2 不使用',
      'local_joint_position':'本臂 arm root 以下全部标量关节，包括手指；本臂编码器/局部 FK 所需',
      'local_joint_velocity':'上述全部关节 dq；A1 用历史差分重构广义加速度',
      'acceleration_source':'LOCAL_ACCELERATION_SENSOR_PROXY 或 LOCAL_CAUSAL_KINEMATICS；不能据此宣称硬件已经有这些通道',
    }
    assert set(schema)=={item.name for item in fields(LocalMeasurementPacket)}
    bodies=[]
    for arm in (0,1):
        bodies.append(dict(arm=arm,joint_count=len(adapter.local_joint_ids[arm]),body_channels=[dict(
            body_id=int(i),name=adapter.model.body(int(i)).name,mass_kg=float(adapter.model.body_mass[int(i)]),
            meaning='COM specific linear acceleration and angular acceleration in world',
            reference='xipos COM; principal inertia rotated by ximat',
            hardware='该刚体局部 IMU/角加速度测量，或经验证的局部刚体运动学重构；传感器偏离 COM 时须含 alpha×r 与 omega×(omega×r) 搬运。当前不证明现有硬件具备。') for i in adapter.subtree_ids[arm]]))
    _write(OUT/'PACKET_SCHEMA.json',dict(fields=schema,arm_channels=bodies,arrays_read_only=True,observer_interface='estimate_arm(LocalMeasurementPacket); batch estimate is independent calls only'))
    text=['# LocalMeasurementPacket 接口与采样说明','',
        '`NominalWrenchEstimator.estimate_arm(packet)` 只接收一臂不可变包，另有固定名义质量/惯量；无 MjData、全局 forward 或 constraint 数据接口。两包 batch wrapper 只独立调用。','',
        '| 字段 | 来源、坐标系、时间和所属臂 |','|---|---|']
    text += [f'| `{name}` | {description} |' for name,description in schema.items()]
    text += ['', '所有动态数组均复制后只读；arm=0/1 分别属于独立机械臂。固定名义参数可共享，运行中的滤波、RBF、导纳和测量历史不共享可写数组。', '',
        '正常时序：上一控制指令已施加 → 1ms 真实积分完成 → 适配层采集同一时刻的 F/T、COM 运动与积分前 q/dq → 缓存 → 下一本臂 Observer → 下一本臂控制。控制前不为 Observer 再 forward。', '',
        '初始化使用最后一个真实预抓取物理步的测量：sample=8.499s，available=8.500s；它在激活 weld 之前采集。8.5s 激活 weld 的 forward 不能作为新测量。首个闭环步完成后，sample=8.500s、available=8.501s。详细时序见 MEASUREMENT_TIMELINE.json。', '',
        'A1 的固定参数只有 dt=1ms 和后向差分，首样本加速度置零。每个离线窗用前一个真实样本初始化，未把零初始化误差混入稳态评分。基座两次速度先统一为 world 原点 twist，再差分；自由基座转动 qvel/qacc 分别由 Rᵀω/Rᵀα 输入本臂局部运动学。局部模型每臂 16 bodies，含 world，无 payload、另一臂、geom、执行器或 equality。', '',
        'A1 保留完整手指自由度。加速度递推包含 cdof_dot*dq、cdof*qdd 及重力基准；Newton–Euler 包含 Iα、ω×Iω 和 COM→EEF 力矩臂，不做零相位滤波。', '',
        'A2 使用每个 distal 刚体的六维加速度代理，而非单个现有腕 IMU。若硬件只装一枚基座/腕 IMU，不能直接得到这些独立手指通道；需要额外传感或经过资格的运动学重构。以下逐一列出当前仿真通道。', '']
    for arm in bodies:
        text += [f'## 臂 {arm["arm"]}：{len(arm["body_channels"])} 个 distal 刚体，{arm["joint_count"]} 个本地关节','',
            '| 刚体 | 名义质量 kg | 实际测量要求 |','|---|---:|---|']
        text += [f'| {b["name"]} | {fmt(b["mass_kg"])} | 每体 COM 的世界线加速度、角加速度及角速度；IMU 或已验证的等效局部重构 |' for b in arm['body_channels']]
        text.append('')
    (OUT/'LOCAL_MEASUREMENT_PACKET_zh.md').write_text('\n'.join(text))
    # Phase-specific output; all values come from executed frozen-window data.
    rows=[]
    for name,v in a['groups'].items():
        for g in ('A0','A1','A2'):
            if g not in v:continue
            n=np.array(v[g]['nRMSE']);ident=np.array(v[g]['identifiable'])
            for arm in (0,1):
                rows.append(f'| {name} | {g} | {arm} | {fmt(v[g]["force_norm_RMS"][arm])} | {fmt(v[g]["moment_norm_RMS"][arm])} | {fmt(100*np.max(n[arm,:3][ident[arm,:3]],initial=0))} | {fmt(100*np.max(n[arm,3:][ident[arm,3:]],initial=0))} |')
    table='\n'.join(['| 窗口 | Observer | 臂 | Force norm RMS误差 N | Moment norm RMS误差 Nm | 最大可辨识Force轴 nRMSE % | 最大可辨识Moment轴 nRMSE % |','|---|---|---:|---:|---:|---:|---:|',*rows])
    (OUT/'OBSERVER_6D_ACCURACY_zh.md').write_text('''# 六维物理精度资格

A0 为精确加载的 P4-S2 原完整双臂名义 Observer，标记 NONCOMPLIANT；A1 为本臂全关节因果运动学重构；A2 为 LOCAL_ACCELERATION_SENSOR_PROXY。A1 静态窗先失败后才启动 A2 评价，无滤波扫描。

冻结输入为 P4-S1 已保存的真实 36 秒轨迹，kappa=2；本轮仅评价其中五个 250ms 窗，每窗另读一个 1ms 历史样本。未积分、未向控制器回灌轨迹，不将此输入视为本轮 B0 连续实验。原始源路径、SHA256、完整逐轴 RMS/峰值、加速度误差、噪声代理和时序见 STAGE_A_ACCURACY.json；全部数组见 STAGE_A_FROZEN_RAW.npz。

当前仓库未找到历史 Observer nRMSE 的原始分母定义（RBF 配置里的 comparator reproduction NRMSE 不是 Observer 指标）。本轮明确采用每臂每轴 RMS(error)/RMS(weld truth)，不加分母下限、不改 2% Force/3% Moment 门槛。可辨识预设为真值变化标准差 >1e-3N / >1e-5Nm；低信噪比通道仍保存原始绝对与归一化误差，不能据零分母宣称通过。

'''+table+'''

Circle 18.000–18.249s 的 Tx 真值 RMS 约 0.000356/0.000369Nm，std 约 0.000297/0.000291Nm。A2 的 Tx nRMSE 18.7606%/17.4221%，高于 3%。绝对误差虽小，仍未达到任务门槛；未提高可辨识阈值把这两个通道排除。A0 在同一通道也失败，因此不能以“与旧版相同”替代物理资格。

仅供离线诊断的 OFFLINE_ORACLE_TORQUE_MAP 使用禁止反馈的真实 payload site 姿态，Circle Tx nRMSE 降至约 0.368%/0.358%。这是既有 site-weld 转矩校准对有限姿态残差敏感的证据，未把该姿态或任何 weld/contact 真值加入正式包或 Observer，也未声称已完全消除全部残差。

真实运动学递推在输入离线真加速度时，与仿真 COM 加速度差峰约 4.8e-12，静态重力误差为零；A1 剩余误差来自当前固定后向差分方案，不能靠删除角项/惯性项取得形式通过。

物理六轴独立注入检查由 PHYSICAL_CONTRACT_CHECKS.json 给出，额外轴混合误差约 1.8e-15，低于 5%。STAGE_A 中的跨轴残差回归保留为相关轨迹诊断，不把多轴相关回归系数直接解释为因果串扰。噪声指标为相邻样本差分 RMS，含真实运动成分；未注入噪声，不构成硬件噪声资格。相位最优滞后仅离线扫描 ±5ms 作诊断，没有平移补偿信号或改评分时间。
''')
    (OUT/'INFORMATION_OWNERSHIP_AUDIT_zh.md').write_text('''# 完整控制链信息来源与边界

| 链路 | 动态信息来源 | 跨臂时序/可写状态 |
|---|---|---|
| 测量适配层 | 仅本臂腕 F/T、root/关节、完整 distal COM 运动；全局 MjData 只在此采集 | 积分完成后缓存；两臂数组分开复制；不读 efc_force/cfrc/contact/weld truth |
| 正式 Observer | 本臂 LocalMeasurementPacket + 静态名义惯量及标定 | estimate_arm 独立；拒绝异臂 subtree；不接收 MjData、不 forward |
| Primary 局部动力学 | 本臂 q/dq、root 位姿/速度、固定 Pinocchio 模型 | 自身静态增益；邻臂位姿/速度只来自 smoother 缓存 |
| reaching | 本臂 delta_a_C_reach 和本臂历史滤波状态 | reach_filter_state_by_arm 独立，3Hz 保持 |
| Full-Band Admittance | 本臂 physical contact − F_E_des − F_I_des | 每臂独立六维 x/v/acc；未减去 F_track，未改动力学或增益 |
| RBF | 本臂 q/dq、执行参考、root twist、重力及历史权重 | 两臂 reference/weights/projection 独立；全程仍由原安全 gate 接受 |
| 100Hz 通信 | MinimalEEFPacket 的序号/tick/time/arm/EEF pose/twist；QualificationPacketV2 的资格协调字段 | _publish 仅 tick%10==0；其间使用原平滑缓存；本次反事实 tick=1 无 publish |
| 静态共享 | schedule、标定、任务参考、不可变 R1 settings、静态模型 | 不引入远端实时输入；保持 kappa=2/R1=OFF/C2=OFF |
| 全局安全/评价 | 原有限性/weld/torque/solver 检查和 _physics_sample | 保留原共享安全拒绝逻辑与离线真值审计，未反馈到本臂 wrench/residual；不认证停机逻辑已经完全分布式 |

实际分支均运行生产本臂测量、Primary、reaching、导纳、执行参考、RBF 和下一力矩，直到 mj_step 前有意中断。两臂分别扰动远端 chassis/mount/arm/finger 的 qpos/qvel/qfrc_applied、所有远端刚体 xfrc_applied，另测 joint2 ctrl +1Nm 和远端 qacc_warmstart。固定接收消息、历史和测量包。Observer、reaching、导纳状态、RBF reference 和最终本臂力矩差均为 0。

同夹具加载 P4-S2 原 Observer 再测 ctrl +1Nm，复现约 0.374N 的本臂 Observer 变化与约 0.015–0.018Nm 的下一力矩变化。详见 CONTROL_CHAIN_FIREWALL.json。反事实均 0 个物理积分步；原全局安全所需的 forward 仍在控制计算之后保留，它不覆盖已缓存的测量包。

独立真实耦合探针把相同初态分别按 Δτ=0/+1Nm 真实积分 1ms，再比较本臂包和 Observer；本臂变化非零属于允许的物理传感反馈。详见 PHYSICAL_COUPLING_SEPARATE_PROBE.json。不能将这 4 个探针物理步称为安全短窗或完整闭环。

检查适用范围为本次合法安全域与所列隐藏字段。保留的全局安全拒绝会读取全局状态/约束 wrench；没有验证所有任意异常状态下的独立停机，也不以本次通过声称解决了这一监督层分布式问题。
''')
    # Save both the delta since handoff and the complete Observer delta to P4-S2.
    changed=[];diff=[];full=[]
    paths=[Path('developsuit/runtime/local_fullband_plant.py'),Path('developsuit/runtime/local_fullband_runtime.py'),
        Path('developsuit/runtime/local_observer_kinematics.py'),Path('developsuit/controllers/local_fullband_admittance_fast.py'),
        Path('developsuit/controllers/fixed_shape_numerics.py'),Path('developsuit/utils/eef_contact_wrench_observer.py'),
        Path('developsuit/observers/contact_wrench_observer.py')]+list(Path('developsuit/p4_s3').glob('*.py'))
    for p in paths:
        old=OUT/'source_at_resume'/p
        before=old.read_text().splitlines(True) if old.exists() else []
        after=p.read_text().splitlines(True)
        delta=list(difflib.unified_diff(before,after,fromfile='at_resume/'+str(p),tofile=str(p)))
        if delta:changed.append(str(p));diff.extend(delta)
        baseline=ROOT/'results/p4_s2_strict_comm100_local_reach_filter_v1/runtime_source'/p
        oldlines=baseline.read_text().splitlines(True) if baseline.exists() else []
        full.extend(difflib.unified_diff(oldlines,after,fromfile='P4S2/'+str(p),tofile=str(p)))
        target=OUT/'source_final'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    (OUT/'CHANGES_SINCE_RESUME.diff').write_text(''.join(diff))
    (OUT/'OBSERVER_VS_P4S2.diff').write_text(''.join(full))
    protected={}
    for name in ('demo/demo_local_fullband_admittance_full_demo.py','developsuit/controllers/rbf_v3.py',
        'developsuit/controllers/local_admittance_r1_settings.py','developsuit/assets/robots/mobile_robot.xml','configs/rbf_v3_frozen_config.json'):
        current=ROOT/name;old=ROOT/'results/p4_s2_strict_comm100_local_reach_filter_v1/runtime_source'/name
        protected[name]=dict(current_sha256=sha(current),P4S2_sha256=sha(old),matches=current.read_bytes()==old.read_bytes())
    _write(OUT/'FROZEN_CONFIGURATION_AUDIT.json',dict(protected=protected,all_match=all(x['matches'] for x in protected.values()),
        changed_since_resume=changed,unrelated_user_changes='preserved, including existing untracked files and deleted results/controller_cleanup_validation.json'))
    (OUT/'REPRODUCE_zh.md').write_text('''# 复现

在项目根目录执行，环境固定为 mujoco_warp_rl：

```bash
source /home/yinwz4/anaconda3/etc/profile.d/conda.sh
conda run --no-capture-output -n mujoco_warp_rl python -m developsuit.p4_s3.accuracy
conda run --no-capture-output -n mujoco_warp_rl python -m developsuit.p4_s3.qualify
conda run --no-capture-output -n mujoco_warp_rl python -m developsuit.p4_s3.report
conda run --no-capture-output -n mujoco_warp_rl python -m developsuit.p4_s3.verify
```

accuracy 只读取报告中有 SHA256 的历史真实轨迹和 archived P4-S2 Observer 做离线评价。qualify 从零创建新 MuJoCo plant，实际执行 8500 预抓取步 + 1 个闭环夹具步；28 个干运行分支在物理积分前中断；物理耦合另有 4 个真实探针步。report 不运行控制，verify 只复核现有结果及工件。

所有输出仅写 results/p4_s3_local_physical_observer_repair_v2/。重复运行会重新生成此目录内同名资格结果，不覆盖历史 P4-S1/P4-S2/G1/G2/36秒基线；需要保留一次资格结果时先复制本目录。source_at_resume 保存本次接手时源码，source_final 为最终测试源码。CHANGES_SINCE_RESUME.diff 区分本次接手后的修改；OBSERVER_VS_P4S2.diff 提供整个 Observer 本地化差异。

本交付没有执行 Stage C/D，也没有提供伪装为 B0/B1 的 36 秒 NPZ。必须先解决 STAGE_A_ACCURACY 中的物理精度失败，再开展后续实验；不能仅因 verify 返回成功而越过该门槛。
''')
    circle=a['groups']['circle']
    summary=f'''# P4-S3 本地 Physical Observer 修复：LOCAL_ACCELERATION_SENSOR_PROXY 精度未取得资格

最终分类：**{classification}**。软件信息泄漏已在本次完整控制链反事实中消除；当前 A1 和 A2 均未通过六维物理精度门槛，因此按任务门控停止，**短窗与两组 36 秒实验均为 NOT_RUN**。不能标记为 LOCAL-OBSERVER-QUALIFIED 或 SENSOR-PROXY-QUALIFIED。

代码实际实现了 packet-only Observer（每臂只保留不可变名义惯量，不保留 MjModel/MjData）、独立采集层、采样/可用时间缓存、本臂全部关节与移动基座的因果加速度递推，以及完整 distal Newton–Euler 补偿。保留 sensor→EEF transport、重力、Iα、ω×Iω、完整六维力矩和 gripper-on-payload 方向，输出 world [Fx,Fy,Fz,Tx,Ty,Tz]。physical residual 仍为 contact−F_E_des−F_I_des；Primary/RBF/Secondary/安全/抓持/动力学和控制增益未调。demo、Primary/reaching 源码、R1 配置、XML 和 RBF 冻结配置均与 P4-S2 字节一致，见 FROZEN_CONFIGURATION_AUDIT.json。

## 已执行与结果

| 阶段 | 实际执行 | 结果 |
|---|---|---|
| A | 5×250 个冻结真实状态，覆盖静态、lift 加速度、Circle、Disturbance、burst；每窗有 1ms 历史 | A1 未通过；A2 在 Circle Tx 未通过；A0 同样未通过 |
| B | 从零预抓取 8500 步、实际夹具 1 步到约 8.501s；双臂各 6 类远端字段、28 个含历史参照的完整控制分支 | 新 Observer 与下一本臂力矩变化均数值零 |
| 物理耦合 | 每个方向 Δτ=0/+1Nm 各真实积分 1ms，共 4 步 | 本臂包/Observer 变化非零，允许的物理反馈 |
| 物理接口 | 重力/COM参考/虚功/六轴独立注入/异臂拒绝/局部递推坐标系 | 通过；真加速度驱动局部递推差峰约 4.8e−12 |
| C 安全短窗 | NOT_RUN | A 精度门控失败；夹具 tick 不属于短窗 |
| D B0 NONCOMPLIANT、B1 36秒 matched | NOT_RUN | 未达到 A/B/C 全通过条件，无本轮连续 36秒原始 NPZ |

## 精度阻断的量化证据

Circle 18.000–18.249s 中 A2 两臂 Tx nRMSE 为 **{100*circle['A2']['nRMSE'][0][3]:.4f}% / {100*circle['A2']['nRMSE'][1][3]:.4f}%**，高于 3%。相应真值 RMS 为 {fmt(circle['A2']['truth_RMS'][0][3])}/{fmt(circle['A2']['truth_RMS'][1][3])}Nm；该轴有可辨识变化，未通过更换归一化分母或提高低信噪比阈值豁免。A2 全三维 moment norm RMS误差约 {fmt(circle['A2']['moment_norm_RMS'][0])}/{fmt(circle['A2']['moment_norm_RMS'][1])}Nm，绝对很小也不能改判为满足相对精度。

离线真实 payload-site 姿态诊断能把 Circle Tx nRMSE 降至约 0.368%/0.358%，提示原 site-weld 转矩校准对非零软约束姿态残差敏感。该量只存在于 OFFLINE_ORACLE_TORQUE_MAP，没有加入正式接口；不能用禁止的真实载荷姿态/约束反力恢复表面精度。当前证据定位了校准边界，但不声称已经证明所有硬件传感方案均不可能解决。

A1 采用固定 1ms 后向差分，无参数扫描；真实加速度驱动同一本臂递推时几乎精确，因而当前因果估计对高频运动的误差仍需解决。A2 的多刚体理想加速度代理不能表述成现有单 IMU 硬件可直接部署。每个刚体的测量要求、参考点和坐标系列于 LOCAL_MEASUREMENT_PACKET_zh.md。

## 通信与物理耦合

CONTROL_CHAIN_FIREWALL.json 同时保存历史 P4-S2 NONCOMPLIANT 参照，复现约 0.374N / 0.015–0.018Nm 隐藏 ctrl 敏感性；新实现同样扰动后为 0。测试覆盖 reaching、导纳、Primary 本地动力学、RBF reference 和最终力矩，没有以仅测 Observer 声称全链通过。原全局安全监护与离线评价仍读取全局真值；本结论限定于合法安全域中的给定隐藏字段，不认证全局停机监护已经完全分布式。详见 INFORMATION_OWNERSHIP_AUDIT_zh.md。

采集层使用真正完成的上一物理步数据，F/T 与惯性补偿同采样时刻；首个包来自 8.499s 预抓取末步，避免使用 8.5s 激活 weld 时 forward 产生的预测缓存。1ms 是仿真采样周期，不代表已实现墙钟 1kHz。Stage B 夹具计算耗时见 CONTROL_CHAIN_FIREWALL.json，不冒充 36秒运行时性能。

## 交付与未测范围

- 接口与字段所有权：[LOCAL_MEASUREMENT_PACKET_zh.md](LOCAL_MEASUREMENT_PACKET_zh.md)、PACKET_SCHEMA.json。
- 六维精度：[OBSERVER_6D_ACCURACY_zh.md](OBSERVER_6D_ACCURACY_zh.md)、STAGE_A_ACCURACY.json、STAGE_A_FROZEN_RAW.npz。
- 完整通信反事实：OBSERVER_INFORMATION_ISOLATION.json、CONTROL_CHAIN_FIREWALL.json、CONTROL_CHAIN_COUNTERFACTUAL_RAW.npz、FROZEN_FIXTURE_RAW.npz、PHYSICAL_COUPLING_SEPARATE_PROBE.json；真实采样时序 MEASUREMENT_TIMELINE.json。
- 完整 12D Internal/Common：OFFLINE_INTERNAL_COMMON_12D.npz 与 OFFLINE_INTERNAL_COMMON_METRICS.json 仅为五个冻结窗的离线比较，使用原 grasp 投影和 moment 权重；不是 B0/B1 36秒性能结果。
- 修改代码：CHANGES_SINCE_RESUME.diff、OBSERVER_VS_P4S2.diff，source_at_resume/source_final。已有用户源码改动和无关文件保留。
- 命令与日志：REPRODUCE_zh.md、COMMANDS_AND_RESULTS.json、STAGE_A.log、STAGE_B.log、REPORT.log、VERIFY.log。
- 未执行的全部项目与原因：NOT_RUN.json。包括短窗安全、36秒 Common/Internal/轨迹/力矩/torque-rate/EEF相对运动/导纳/通信总数/墙钟成本的 matched 比较，以及真实硬件噪声与延迟资格。

局部加速度递推核对了 MuJoCo 的公开实现：`mj_rne` 使用临时加速度数组，本轮显式递推本地模型的 cacc，未调用完整闭链动力学求解。来源：[MuJoCo engine_core_smooth.c](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_core_smooth.c)。
'''
    (OUT/'REPORT_zh.md').write_text(summary)
    # Scientific export: Circle weak moment, including forbidden offline oracle.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    t=raw['circle_time']
    for arm,ax in enumerate(axes):
        for key,label,style in [('truth','weld truth','-'),('A2','local sensor proxy','--'),('OFFLINE_ORACLE_TORQUE_MAP','OFFLINE orientation oracle',':')]:
            ax.plot(t,1000*raw['circle_'+key][:,arm,3],style,label=label)
        ax.set_ylabel(f'Arm {arm} Tx (mN m)');ax.grid(alpha=.3);ax.legend(fontsize=8)
    axes[-1].set_xlabel('Frozen physical trajectory time (s)')
    fig.suptitle('Stage A: Circle moment accuracy fails; no Stage C/D run')
    fig.tight_layout();fig.savefig(OUT/'CIRCLE_MOMENT_ACCURACY.png',dpi=160);fig.savefig(OUT/'CIRCLE_MOMENT_ACCURACY.pdf');plt.close(fig)
    print(json.dumps(status,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
