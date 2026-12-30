from adapter import *
import traceback
def run(c,g,b):
 start=time.time();p=path6(c,g,b)
 if (p/'done.json').exists():return
 if p.exists():p.rename(p.with_name(p.name+'.failed.'+str(time.time_ns())))
 p.mkdir();r=configure(c,g);d=r.data;m=r.model;assert sha(H6/'adapted_compute.py')==hashlib.sha256(r.code.encode()).hexdigest()
 t=dict(schedule(c));ref=t['mount_reference'].copy()
 if b=='00':ref*=0
 v={};eq=[e['equality'] for e in r.entries];sites=[e['eef'] for e in r.entries]
 mj.mj_saveModel(m,str(p/'model.mjb'),None)
 (p/'meta.json').write_text(json.dumps(dict(arms=r.entries,act=r.actuators,sign=r.observer.sign,cal=r.calibration['grasps']),default=lambda x:x.tolist()))
 for j in range(16500):
    idx=8500+j
    q=d.qpos.copy();vel=d.qvel.copy();warm=d.qacc_warmstart.copy()
    packets=r.acquisition.last_packets
    a=r.compute(*(t[k][idx] for k in ['desired_pose','desired_twist','desired_acceleration']),idx*.001)
    r.apply(a,ref[idx]);tau=d.actuator_force[r.actuators].ravel()
    sel=(d.efc_type==0);force=[];ep=[];lift=[]
    for i,e in enumerate(eq):
        w=np.zeros(m.nv);mask=sel&(d.efc_id==e);assert mask.sum()==6
        mj.mj_mulJacTVec(m,d,w,np.where(mask,d.efc_force,0.));force.append(w);ep.append(d.efc_pos[mask])
        qq=np.empty(4);mj.mju_mulQuat(qq,d.xquat[1],m.site_quat[m.eq_obj2id[e]])
        lift.append(d.xquat[m.site_bodyid[sites[i]]]@qq)
    row={k:x for k,x in a.items() if isinstance(x,np.ndarray) and not k.startswith(('old_','primary_motion_packet_eef','hf_','ODE_','LF_','internal_'))}
    row.update(q=q,v=vel,acc=d.qacc,applied=d.qfrc_applied,ctrl=d.ctrl,warm=warm,passive=d.qfrc_passive,bias=d.qfrc_bias,actuator=d.qfrc_actuator,constraint=d.qfrc_constraint,tau=tau,forces=force,ep=ep,lift=lift,sites=d.site_xpos[sites],com=d.xipos[1],mount=ref[idx],time=d.time,watch=[d.ncon,d.nefc,max(d.solver_niter),d.warning.number.sum(),d.eq_active[eq].all(),sum(sum(l.projection_count.values()) for l in r.locals)],input=[np.concatenate([x.pose,x.twist,x.q,x.dq,x.sensor_wrench]) for x in packets],net=a['communication_deliveries'])
    if not j:
        for k,x in row.items():v[k]=np.lib.format.open_memmap(p/(k+'.npy'),mode='w+',shape=(16500,*np.shape(x)),dtype=float)
    for k,x in row.items():v[k][j]=x
    if j%1000==0:print(idx,mx(tau),flush=True)
    assert abs(d.time-(idx+1)*.001)<1e-8 and d.eq_active[eq].all() and not d.warning.number.sum() and mx(tau-a['torque_requested'])<1e-9
 for x in v.values():x.flush()
 assert all(l.update_count==16500 for l in r.locals)
 (p/'done.json').write_text(json.dumps(dict(case=c,scheme=g,branch=b,steps=16500,start=start,seconds=time.time()-start,worker=sha(H6/'worker6.py'),model=sha(p/'model.mjb'),input=sha(folder(c)/'TASK_SCHEDULE.npz'),state=sha(p/'q.npy'),control=sha(p/'tau.npy'),config=sha(H6/'configuration.json'))))
if __name__=='__main__':run(*sys.argv[1:])
