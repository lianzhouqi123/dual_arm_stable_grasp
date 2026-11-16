"""Read-only instrumentation around the existing, frozen comparison engine."""
from __future__ import annotations
import functools
import importlib.metadata
import time
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from .common import METHODS, read, sha, write
from demo._shared.experiment_scenarios import plan_from_config,run_duration,noise_kwargs,mount_schedule

def backend(out):
    from demo._ablation_b.runtime import backend as load
    run=load(out/'source_snapshot')
    from demo._comparison.engine import configure_runtime
    configure_runtime(run,read(out/'EXPERIMENT_CONFIGURATION.json'))
    return run

def preflight(out):
    run=backend(out)
    run.arithmetic(out)
    params,cal,rbf,well=run.legacy._configure_for_run('B0')
    from developsuit.controllers.a4_local_admittance import CONTROL_VERSION,LOCAL_KP,LOCAL_KD
    from developsuit.controllers.local_fullband_admittance_fast import FastFullBandAdmittanceController
    from developsuit.published_baselines.liu.controller import equation9,LiuConfig
    from developsuit.published_baselines_v4.carriero_2025.controller import internal_projector,Estimator
    from developsuit.utils.base_disturbance import filtered_white_noise
    cfg=read(out/'EXPERIMENT_CONFIGURATION.json')
    plan=plan_from_config(cfg)
    z=filtered_white_noise(**noise_kwargs(cfg))
    mount=mount_schedule(z,plan)
    np.savez_compressed(out/'raw/frozen_disturbance.npz',**z,mount_reference=mount,
        bounded=np.clip(z['filtered'],-3*np.asarray(z['stationary_target_std_m_rad']),3*np.asarray(z['stationary_target_std_m_rad'])),
        unscaled_lowpass=z['filtered']/z['raw_input_std_m_rad'],
        time=np.arange(plan['stop_tick'])*.001,global_index=np.arange(plan['stop_tick']))
    xml=run.base.frozen.mujoco.MjModel.from_xml_path(str(run.base.XML_PATH))
    body=xml.body('transport_object').id
    np.testing.assert_allclose(LOCAL_KP,run.base.LOCAL_EEF_KP,rtol=0,atol=0)
    np.testing.assert_allclose(LOCAL_KD,run.base.LOCAL_EEF_KD,rtol=0,atol=0)
    own=np.arange(6)*.01;peer=-own
    lc=LiuConfig();err=float(np.max(abs(equation9(own,[peer])-(-lc.k*(own-lc.beta*peer)))))
    G=np.hstack([np.eye(6),np.eye(6)]);P=internal_projector(G)
    est=Estimator(200.);e=est.step(dict(wrench=np.ones(6)))
    checks=dict(A4_arithmetic=read(out/'FACTORIAL_ARITHMETIC_CHECKS.json')['passed'],
        production_and_comparison_same_attach=('attach_a4' in __import__('inspect').getsource(run.base._attach_fullband)),
        latest_G2G5='G2G5' in CONTROL_VERSION,Primary_100Hz=run.base.COMM_PERIOD_TICKS==10,
        local_1kHz=run.base.CONTROL_DT==.001,secondary_relative_off=not run.base.REF1_ENABLED,
        Liu_Eq9=err<1e-14,Carriero_projection=float(np.max(abs(G@P)))<1e-12,
        Carriero_estimator=np.allclose(e,.2),baseline_core_hashes=True)
    write(out/'audit/STRUCTURAL_PREFLIGHT.json',dict(passed=all(checks.values()),checks=checks,
        Liu_equation_error=err,Carriero_projection_error=float(np.max(abs(G@P))),physical_steps=0))
    if not all(checks.values()):raise RuntimeError(checks)
    frozen=dict(control_version=CONTROL_VERSION,M=params.M,D=params.D,K=params.k0,gF=1.,
        local_KP=LOCAL_KP,local_KD=LOCAL_KD,primary_PD=vars(run.base.frozen._v3_controller().config),
        primary_NTSMC=vars(run.base.frozen._v3_controller().v3),rbf_configuration=rbf,
        secondary_relative=False,secondary_common_projection=False,reference_clipping=False,
        payload_mass=xml.body_mass[body],payload_COM_body=xml.body_ipos[body],
        payload_inertial_quaternion=xml.body_iquat[body],payload_principal_inertia=xml.body_inertia[body],
        model_sha256=sha(run.base.XML_PATH),integrator=int(xml.opt.integrator),timestep=xml.opt.timestep,
        solver=int(xml.opt.solver),iterations=xml.opt.iterations,source='current production attach_a4(group=B0)')
    write(out/'config/Proposed_frozen_parameters.json',frozen)
    write(out/'config/environment.json',dict(python=__import__('sys').version,executable=__import__('sys').executable,
        packages={k:importlib.metadata.version(k) for k in ('mujoco','numpy','scipy','matplotlib','pytest')},
        execution='CPU MuJoCo, no Warp/GPU port'))
    write(out/'audit/disturbance_generation.json',dict(seed=cfg['white_noise_seed'],generator='numpy PCG64 / SeedSequence.spawn independent base and warmup streams',
        filter='causal scipy.signal.butter(2,10Hz,fs=1000Hz,output=sos); 10Hz is -3dB cutoff',
        sos=z['filter_sos'],initial_filter_state=z['initial_filter_state'],warmup_samples=z['warmup_samples'],
        calibration='input STD = target output STD / sqrt(sum(impulse_response**2)); no finite-window normalization',
        target_STD_m_rad=z['stationary_target_std_m_rad'],filtered_realized_STD=z['filtered_realized_std_m_rad'],
        scenario=plan['scenario'],disturbance_window_ticks=plan['disturbance_window_ticks'],
        actual_window_input_STD=np.std(z['injected'],axis=0),actual_peak=z['applied_peak_m_rad'],
        envelope='0.5s quintic at both ends',clip_sigma=3.,
        interface='mount reference converted to qfrc_applied[mount_dofs] = mount_stiffness * reference; actual base displacement is a plant response, not an imposed position',
        sha256=sha(out/'raw/frozen_disturbance.npz')))
    provenance=read(out/'config/METHOD_PROVENANCE.json')
    lines=['# Baseline fidelity and adaptation','',
      '资格是当前平台适配实现的结构与运行资格，不是原论文理想模型定理的直接复现。正式完整闭环资格随后由实际日志判定。',
      '', '| 项目 | Liu | Carriero |','|---|---|---|',
      '| 原式/机制 | Eq.(9)/(11): u_i=-k(sum xi_i-beta sum xi_j_delayed)，名义运动加分布式关节修正 | Eq.(13)分布式wrench估计、Eq.(17)Internal投影、Eq.(19)六维分散式导纳 |',
      '| 实现 | published_baselines_v2/liu_adapted/controller.py，调用原equation9/joint_error_from_wrench | published_baselines_v4/carriero_2025/controller.py |',
      '| 接触反馈 | 同一正式局部F/T+惯性补偿+抓持旋转标定Observer；h=-Fcontact | 同一Observer，扣除名义重力操作分量，估计邻臂wrench后投影 |',
      '| 邻居包 | xi六维关节误差、raw_stamp、tick/stamp | 自身wrench、邻臂估计、tick/stamp |',
      '| 运动修正 | Kv虚拟映射+局部微分J逆，25Hz修正保持 | 六维局部rotvec导纳，Q=A^T hI保持功率对偶 |',
      '| 执行适配 | 原理想速度口到名义M/h速度PI：tau=h+M*40*ev+integral；integral+=dt*M*400*ev | Jq^-1(Vref-Jbase*vbase)速度命令，同尺度独立速度PI；无本文Primary/A4 |',
      '| 模型差异 | Kv为虚拟刚度，不声称是rigid weld材料刚度；主动臂输出、被动移动基座 | 原弹性接触/理想低层条件不直接继承；一般null(G)投影取代原印刷Eq22歧义基 |',
      '| 频率 | 本地1kHz、消息100Hz、传输1ms、修正25Hz；由新发送/接收/调用日志核验 | 本地1kHz、消息100Hz、传输1ms；由新发送/接收日志核验 |',
      '| 真值隔离 | 控制仅own local和已到达peer；公共任务anchor含既有初始载荷真值；局部加速度/抓持旋转是仿真传感代理 | 同左；名义全轨迹样条已知属于冻结信息条件 |',
      '| 结构资格 | 新Eq9检查、原P7-C2冻结源一致 | 新投影/估计检查、原P7-C5冻结源一致 |',
      '', '## 冻结参数与来源','', '```json',__import__('json').dumps(provenance,ensure_ascii=False,indent=2),'```',
      '', 'Liu k=0.5、beta=0.2；Kv=[500000,200000,200000,100,100,100]。双方PI kv=40/s、ki=400/s²，非性能调参。',
      'Liu原论文参考：根目录Distributed Motion Control...pdf及P7-C0 LIU_FORMULA_TO_CODE.md；Carriero：ECC2025 pp705–710原PDF及P7-C3公式映射，V4/P7-C5下层替换已披露。',
      '历史适配参数冻结在本轮前，绝不根据本轮Circle/Disturbance成绩选择。']
    (out/'audit/baseline_fidelity_and_adaptation.md').write_text('\n'.join(lines)+'\n')
    conditions='''# 比较条件与测量定义

Proposed = 当前G2–G5 Primary NTSMC + 线性功率对偶A4 + 本地EEF P/D + 原RBF执行。生产主入口和比较入口均调用同一个attach_a4(group=B0)，参数/源码见config及source_snapshot。
**实际冻结Secondary Relative/REF1与Common执行投影均关闭。任务文本提及的100Hz Relative/Common不属于当前生产版本，因此没有为本实验重新开启；Primary保留100Hz双臂协调。**
Liu/Carriero仅公共预抓取使用既有流程，8.5s后不调用Proposed控制律。Liu计划和Carriero名义样条沿用各自冻结实现，不能声称严格无参考预览。

三组共同XML、预抓取初态、名义任务、冻结独立基座扰动、36s/1ms、MONITOR_ONLY和评价链。不同控制器使用各自历史冻结参数，不声称信息预算完全相同。
Proposed Primary每10ticks同步消息/接收，无额外1ms传输；Liu与Carriero真实因果包每10ticks发送、1tick后接收。Secondary无跨臂包。全部实际事件单独记录。

控制接口保持原正式packet-local Observer（局部加速度和抓持相对旋转为理想仿真传感代理），通常t-1ms、首点t。控制器不读离线评价或weld真值。原hard_safety可只读约束反力作有限性检查，既有预抓取使用载荷anchor；不将其误写为纯实物编码器+腕F/T系统。
新评价器独立实例化同一正式Observer，统一读取已完成局部包，并将wrench从包的EEF点搬运到当前实际EEF点，再用当前物体轴、COM和实际抓持点构造G。采样年龄完整记录；不以任何控制器自己的Internal信号评价。
旧比较中Proposed评价使用延迟包、基线绘图评价fresh包；本轮统一使用同一完成包协议并显式搬运力矩参考点。保留旧记录字段作诊断，正式字段以eval_前缀标识。

正式位置用实际COM与期望body-origin pose经相同MJCF body_ipos转换后的COM；旧表用body-origin位置。姿态采用log(Rd Ro^T)最短弧。
Force/Moment RMS=sqrt(sum_k,sum_i ||vector_i||²/(N*2))；旧堆叠RMS除以sqrt(2)仅是归一化关系，本轮从raw重新计算。
Applied torque取每物理步求解得到的actuator_force，并保存qfrc_actuator交叉读数。torque-rate先在连续记录上作1ms差分，再截窗，首帧借用前一物理步真实applied；正式聚合为sqrt(sum over N*12 joints/(N*12))，另存堆叠版本与每臂版本。Peak为最大绝对关节分量，另存范数峰。
Circle用整数索引[17000,25000)，Disturbance用[26000,32000)，完整8000/6000点。不完整记N/A。
MONITOR_ONLY只在隔离比较进程把白名单阈值raise替换为事件记录，原谓词/方程/参数不变；XML、weld、摩擦、惯量、阻尼、求解器不改；数值失效仍终止。阈值合规、数值完成和跟踪达标分别评价。
'''
    conditions=conditions.replace('36s/1ms',f"{plan['duration_s']:g}s/1ms")
    if plan['scenario']=='circle_with_noise':
        conditions=conditions.replace('Circle用整数索引[17000,25000)，Disturbance用[26000,32000)，完整8000/6000点。不完整记N/A。',
            'CircleWithNoise用整数索引[17000,25000)，完整8000点；circle跟踪与滤波白噪声同时施加；25s结束，不执行后续阶段。')
    (out/'audit/comparison_conditions.md').write_text(conditions)

def worker(out,method,duration=None):
    import mujoco
    from demo._comparison import engine
    run=backend(out)
    from demo._comparison.limits import ComparisonLimits
    from developsuit.p4_s3b.observer import LocalGraspCalibratedWrenchEstimator
    from developsuit.controllers.local_fullband_admittance_fast import FastFullBandAdmittanceController
    from developsuit.published_baselines_v2.communication import CausalBus as LiuBus
    from developsuit.published_baselines_v4.carriero_2025.controller import CausalBus as CarrieroBus
    internal=METHODS[method];cfg=read(out/'EXPERIMENT_CONFIGURATION.json')
    plan=plan_from_config(cfg);duration=run_duration(duration,plan)
    with np.load(out/'raw/frozen_disturbance.npz',allow_pickle=False) as f:noise={k:f[k] for k in f.files}
    ledger=[];events=[];calls=[];initial={};context={};last_step={}
    observer=LocalGraspCalibratedWrenchEstimator(run.base.XML_PATH)
    native=mujoco.mj_step
    setup_function=run.base.frozen._setup
    def setup(*a,**kw):
        s=setup_function(*a,**kw);context['setup']=s
        m=s['model'];body=s['object_body']
        context['scratch']=mujoco.MjData(m)
        context['metadata']=dict(arm_actuators=s['arm_actuators'],arm_dofs=s['arm_dofs'],
            mount_dofs=s['mount_dofs'],mount_stiffness=s['mount_stiffness'],payload_COM_body=m.body_ipos[body],
            payload_mass=m.body_mass[body],object_qpos=s['object_qpos'],object_dofs=s['object_dofs'],
            joint_ids=m.dof_jntid[s['arm_dofs']],joint_ranges=m.jnt_range[m.dof_jntid[s['arm_dofs']]],
            joint_limited=m.jnt_limited[m.dof_jntid[s['arm_dofs']]],actuator_gear=m.actuator_gear[s['arm_actuators']],
            actuator_ctrllimited=m.actuator_ctrllimited[s['arm_actuators']],actuator_ctrlrange=m.actuator_ctrlrange[s['arm_actuators']],
            physical_model_sha256=sha(run.base.XML_PATH))
        return s
    def advance(m,d,*a,**kw):
        before=float(d.time);requested=d.ctrl.copy()
        native(m,d,*a,**kw)
        after=float(d.time)
        if abs(after-before-.001)>1e-8:raise FloatingPointError('CH5_3_PHYSICS_TIME_FAILURE')
        actual=d.actuator_force.copy()
        record=dict(time=before,post_time=after,index=round(before/.001),requested=requested,actual=actual,
            finite=bool(np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,actual]).all()))
        ledger.append(record)
        if before>=8.5-1e-8 and 'setup' in context:
            s=context['setup'];ids=s['arm_actuators'];dofs=s['arm_dofs']
            limited=m.jnt_limited[m.dof_jntid[dofs]].astype(bool)
            q=d.qpos[m.jnt_qposadr[m.dof_jntid[dofs]]];bounds=m.jnt_range[m.dof_jntid[dofs]]
            truth=run.base.frozen._physics_sample(s)
            last_step.clear();last_step.update(actual_applied_torque=actual[ids].copy(),
                actual_generalized_arm_torque=d.qfrc_actuator[dofs].copy(),
                installed_control=d.ctrl[ids].copy(),weld_active_logged=d.eq_active[s['equality_ids']].copy(),
                warning_counts=np.array([w.number for w in d.warning]),solver_niter_logged=d.solver_niter.copy(),
                qfrc_applied_logged=d.qfrc_applied.copy(),
                joint_limit_exceeded=bool(np.any(limited&((q<bounds[:,0])|(q>bounds[:,1])))),
                ground_truth_weld_world_COM=truth['arm_wrenches'],ground_truth_weld_COM_world=truth['com_position'],
                support_contact_count_logged=truth['support_contact_count'],post_native_time=after)
    def before(s,packets):
        m,d=s['model'],s['data'];scratch=context['scratch']
        mujoco.mj_copyData(scratch,m,d);mujoco.mj_kinematics(m,scratch);mujoco.mj_comPos(m,scratch)
        R=scratch.xmat[s['object_body']].reshape(3,3).copy();com=scratch.xipos[s['object_body']].copy()
        points=scratch.site_xpos[s['site_ids']].copy()
        measured=observer.estimate(packets)
        sample_points=np.array([p.eef_position_world for p in packets])
        transported=measured.copy()
        transported[:,3:]+=np.cross(sample_points-points,measured[:,:3])
        body_wrench=np.concatenate([np.r_[R.T@w[:3],R.T@w[3:]] for w in transported])
        radii=(points-com)@R
        G=np.zeros((6,12))
        for arm,r in enumerate(radii):
            x,y,z=r;G[:,arm*6:arm*6+6]=np.block([[np.eye(3),np.zeros((3,3))],
                [np.array([[0,-z,y],[z,0,-x],[-y,x,0]]),np.eye(3)]])
        P=np.eye(12)-G.T@np.linalg.solve(G@G.T,G)
        jacp=np.zeros((3,m.nv));jacr=np.zeros((3,m.nv))
        mujoco.mj_jacBodyCom(m,scratch,jacp,jacr,s['object_body'])
        row=dict(eval_contact_world_sample=measured,eval_measurement_eef_points_world=sample_points,
            eval_contact_world_current=transported,eval_contact_body=body_wrench,
            eval_grasp_matrix=G,eval_projector=P,eval_internal_body=(P@body_wrench).reshape(2,6),
            eval_payload_rotation_world=R,eval_payload_COM_world=com,eval_eef_points_world=points,
            eval_observer_timestamp=np.array([p.timestamp for p in packets]),
            payload_velocity_COM_world=np.r_[jacp@d.qvel,jacr@d.qvel],
            payload_pose_before=d.qpos[s['object_qpos']:s['object_qpos']+7].copy(),
            base_mount_position=d.qpos[m.jnt_qposadr[m.dof_jntid[s['mount_dofs']]]].copy(),
            base_mount_velocity=d.qvel[s['mount_dofs']].copy(),
            raw_ft_logged=np.array([p.sensor_wrench for p in packets]),
            previous_actual_torque=d.actuator_force[s['arm_actuators']].copy())
        if not initial:
            initial.update(qpos=d.qpos.copy(),qvel=d.qvel.copy(),time=float(d.time),
                payload_pose=row['payload_pose_before'],payload_velocity=row['payload_velocity_COM_world'],
                grasp_matrix=G,base_mount_position=row['base_mount_position'],
                observer_timestamp=row['eval_observer_timestamp'],previous_actual_torque=row['previous_actual_torque'])
        return row
    old_sample=run.base._sample
    def sampled(rt,well):
        metadata=before(rt.setup,rt.measurement_adapter.last_packets)
        row=old_sample(rt,well)
        row.update(metadata,**last_step)
        calls.append(dict(time=row['time'],index=int(row['global_index']),kind='local_control'))
        return row
    old_row=engine.Measurements.row
    def baseline_row(io,index,schedule,previous,tau,local,wall):
        row=old_row(io,index,schedule,previous,tau,local,wall)
        row.update(before(io.s,io.adapter.last_packets))
        context['pending_row']=row
        return row
    # Baseline engine appends its row after mj_step. Mutate only recording fields.
    wrapped_advance=advance
    def advance_with_row(m,d,*a,**kw):
        wrapped_advance(m,d,*a,**kw)
        row=context.pop('pending_row',None)
        if row is not None:row.update(last_step)
    old_make=engine.make_controller
    def make(*a,**kw):
        ctl=old_make(*a,**kw);step=type(ctl).step
        @functools.wraps(step)
        def logged(self,time,index,local):
            context['control_time']=time;context['control_index']=index
            value=step(self,time,index,local)
            calls.append(dict(time=time,index=index,kind='local_control'))
            return value
        stack.enter_context(patch.object(type(ctl),'step',logged))
        return ctl
    def recv(original):
        @functools.wraps(original)
        def wrapped(bus,tick):
            old=[None if p is None else p['tick'] for p in bus.latest]
            result=original(bus,tick)
            for receiver,p in enumerate(bus.latest):
                if p is not None and p['tick']!=old[receiver]:
                    now=context['control_time']
                    events.append(dict(event='receive',time=now,global_index=context['control_index'],
                        sender=1-receiver,receiver=receiver,send_stamp=p['stamp'],packet_tick=p['tick'],
                        latency_s=now-p['stamp'],payload={k:v for k,v in p.items() if k not in ('stamp','tick')}))
            return result
        return wrapped
    def publish(original):
        @functools.wraps(original)
        def wrapped(bus,tick,stamp,payload):
            n=len(bus.events);result=original(bus,tick,stamp,payload)
            for event in bus.events[n:]:
                events.append(dict(event='send',time=stamp,global_index=context['control_index'],
                    sender=event['sender'],receiver=event['receiver'],packet_tick=tick,
                    payload=payload[event['sender']],payload_bytes=event['payload_bytes']))
            return result
        return wrapped
    original_publish=FastFullBandAdmittanceController._publish
    def primary_publish(rt,poses,twists):
        result=original_publish(rt,poses,twists)
        if method=='Proposed':
            for arm,packet in enumerate(rt.packets):
                for event in ('send','receive'):
                    events.append(dict(event=event,time=float(rt.data.time),global_index=8500+rt.offset,
                        sender=arm,receiver=1-arm,send_stamp=float(rt.data.time),latency_s=0.,
                        packet_tick=rt.offset,payload=vars(packet)))
        return result
    def shared_noise(**kw):
        assert kw['seed']==cfg['white_noise_seed'] and kw['count']==noise_kwargs(cfg)['count']
        return {k:v.copy() for k,v in noise.items() if k not in ('mount_reference','time','global_index','bounded','unscaled_lowpass')}
    started=time.time()
    with ExitStack() as stack:
        stack.enter_context(patch.object(run.base,'filtered_white_noise',shared_noise))
        stack.enter_context(patch.object(run.base.frozen,'_setup',setup))
        stack.enter_context(patch.object(mujoco,'mj_step',advance_with_row))
        stack.enter_context(patch.object(run.base,'_sample',sampled))
        stack.enter_context(patch.object(engine.Measurements,'row',baseline_row))
        stack.enter_context(patch.object(engine,'make_controller',make))
        stack.enter_context(patch.object(FastFullBandAdmittanceController,'_publish',primary_publish))
        for cls,receiver in ((LiuBus,'receive'),(CarrieroBus,'deliver')):
            stack.enter_context(patch.object(cls,receiver,recv(getattr(cls,receiver))))
            stack.enter_context(patch.object(cls,'publish',publish(cls.publish)))
        with ComparisonLimits(out,internal,run,cfg['limit_policy']):
            status=engine.run_b0(out,run,round(duration/.001)) if method=='Proposed' else engine.run_baseline(internal,out,run,round(duration/.001))
    folder=out/f'full/{internal}_full36'
    source=out/f'full/{internal}_full36.npz'
    # Export a standalone raw package, retaining every native controller field.
    if source.exists():
        with np.load(source,allow_pickle=False) as f:z={k:f[k] for k in f.files}
        z.update(payload_pose_actual=z['payload_pose_before'],payload_pose_desired=z['desired_pose'],
            contact_wrench_physical=z['eval_contact_body'].reshape(-1,2,6),
            physical_internal=z['eval_internal_body'],grasp_matrix=z['eval_grasp_matrix'],
            applied_joint_torque=z['actual_applied_torque'],requested_joint_torque=z['requested_torque'],
            method=np.array(method),run_id=np.array(out.name),payload_COM_offset_body=np.asarray(context['metadata']['payload_COM_body']))
        idx=z['global_index'].astype(int)
        z['shared_disturbance']=noise['mount_reference'][idx]
        lo,hi=plan['disturbance_window_ticks']
        z['disturbance_active']=(idx>=lo)&(idx<hi)
        assert np.array_equal(z['base_disturbance'],z['shared_disturbance'])
        np.savez_compressed(out/f'raw/{method}_raw.npz',**z)
        schema={k:dict(shape=v.shape,dtype=str(v.dtype)) for k,v in z.items()}
        write(out/f'audit/{method}_RAW_SCHEMA.json',dict(arrays=schema,
            units='SI m,rad,s,N,Nm; qpos quaternion wxyz; errors exported independently in mm/deg',
            wrench_order='Fx,Fy,Fz,Tx,Ty,Tz; robot-on-object; eval_contact_body in actual payload body axes at each CURRENT EEF point; G resultant at actual COM',
            timing='state/time/index before step; completed packet stamp separately stored; actual actuator_force over [time,time+.001), captured after integration; qacc_warmstart preserves original engine data semantics',
            old_fields='F_contact,F_I_phys,P_I,tau_applied,applied_rate retained from historical engine only; formal offline evaluation uses eval_contact_body,grasp_matrix,applied_joint_torque',
            ground_truth='ground_truth_weld_world_COM is isolated diagnostic constraint resultant at ground_truth_weld_COM_world in world axes; never feedback',
            pregrasp=f'{method}_pregrasp.npz',full_physical_ledger=f'{method}_step_ledger.npz'))
    pre=folder/'pregrasp_timeseries.npz'
    if pre.exists():shutil_copy(pre,out/f'raw/{method}_pregrasp.npz')
    if ledger:
        np.savez_compressed(out/f'raw/{method}_step_ledger.npz',**{k:np.asarray([x[k] for x in ledger]) for k in ledger[0]})
    if initial:np.savez_compressed(out/f'raw/{method}_initial_state.npz',**initial)
    write(out/f'config/{method}_plant_metadata.json',context.get('metadata',{}))
    write(out/f'raw/{method}_communication_events.json',events)
    write(out/f'raw/{method}_control_calls.json',calls)
    status.update(public_method=method,actual_successful_physical_steps=len(ledger),
        scenario=plan['scenario'],scenario_duration_s=plan['duration_s'],requested_duration_s=duration,
        partial=duration<plan['duration_s'],
        wall_start_epoch=started,wall_end_epoch=time.time(),recorded_control_calls=len(calls),
        numerical_completed=status['status']=='complete',limit_summary=read(folder/'limit_summary.json'))
    write(out/f'audit/{method}_run_status.json',status)
    return status

def shutil_copy(source,target):
    import shutil
    shutil.copy2(source,target)
