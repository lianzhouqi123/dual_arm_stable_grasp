from measures7 import *
from cases import cases as jobs4,scale4,old4,stiff4
import core as co,mujoco as mj
root=Path(os.environ['RR'])
def paths(key):
 t,l=jobs4[key];b=key.startswith('B');g=t.startswith('G')
 new=root/'raw'/key/('G4_11' if g else ('B3/B3_' if b else 'F11/V23_')+t)
 return new,path7('B3' if b else 'P0',tags7('G4' if g else t)[1])
def extract(p,g,b):
 a=lambda k:np.load(p/(k+'.npy'),'r')
 if g:
    q=a('q');vel=a('v');acc=a('acc');warm=a('warm');sites=a('sites');tau=a('tau');rate=diff6(tau);obs=a('contacts_feedback');fd=a('desired_contact');weld=a('forces')[:,:,:6];u=a('mount');app=a('applied');cmd=a('torque_requested');des=a('desired_payload_pose');vd=a('desired_payload_twist')
    pose=a('actual_eef_pose');tw=a('actual_eef_twist');packet=a('input');reach=a('primary_filtered_reaching');info=js(p/'meta.json');ids=[x['root'] for x in info['arms']];s=a('watch');watch=s[:,[0,2,3,5]];rbf=a('RBF_torque');update=a('local_RBF_update_counts');wt=a('RBF_weight_norm');dq=a('joint_dq');dd=a('joint_acceleration');age=a('primary_packet_age');ageerr=mx(age-.001*(np.arange(len(q))%10)[:,None])
    eq=lfilter([1/1.002],[1,-1/1.002],np.concatenate([dq[:1]*0,np.diff(dq,axis=0)-.001*dd[1:]]),axis=0)
    sq=dq-eq
 else:
    z=logdata(p);both=lambda k:np.stack([a(k+str(i)) for i in range(2)],1)
    q=z['qpos'];vel=z['qvel'];acc=a('qacc');warm=z['qacc_warmstart'];sites=a('truePose');tau=z['actual_applied_torque'];rate=z['actual_applied_rate'];obs=z['contact_control_world'];fd=both('static')+both('u')/np.sqrt(2);weld=both('weld')[:,:,:6];u=np.load(p/'disturbance/matched_disturbance.npz')['mount_reference'][8500:];app=z['actual_qfrc_applied'];cmd=z['requested_torque'];des=z['desired_pose'];vd=z['nominal_eef_twist'][:,0];pose=z['actual_eef_pose_fresh'];tw=z['actual_eef_twist'];packet=np.concatenate([a('local_input'),z['raw_ft']],2);reach=both('delta_a_C_reach_filtered');ids=js(p/'setup.json')['roots'];watch=np.c_[a('ncon'),z['solver_niter'].reshape(len(q),-1).max(1),z['warning_counts'].reshape(len(q),-1).max(1),a('projection').sum((1,2))];rbf=z['RBF_torque'];wt=z['local_RBF_weight_norm'];update=a('updates');dq=both('dq');sq=both('qdot_r');eq=dq-sq;ageerr=mx(z['communication_packet_age_s'].ravel()-.001*(np.arange(len(q))%10))
 n=len(ids);R=rotation(q[:,3:7]);Rd=rotation(des[:,3:7]);off=R@np.array([.02,0,.008]);com=q[:,:3]+off
 fc=np.concatenate([weld[:,:,:3],mv(R[:,None],weld[:,:,3:])+np.cross(q[:,None,:3]-sites,weld[:,:,:3])],2)
 I=system(fc,sites-average(sites))[0];E,W=system(fc-fd,sites-average(sites));W[:,3:]+=np.cross(sites.mean(1)-com,W[:,:3])
 om=mv(R,vel[:,3:6]);assert mx(vd[:,3:])<1e-10
 V=np.c_[vel[:,:3]+np.cross(om,off),om]-vd
 ii=9+21*np.arange(n)[:,None]+np.arange(6);mount=q[:,ii+1]
 m=mj.MjModel.from_binary_path(str(p/('model.mjb' if g else 'plant.mjb')));d=mj.MjData(m);out=np.empty((16500,n,19));J=np.empty((6,m.nv));A=J.copy()
 for k in range(len(q)):
    d.qpos[:]=q[k];d.qvel[:]=vel[k];mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d)
    for i,h in enumerate(ids):
        mj.mj_jacBody(m,d,J[:3],J[3:],h);mj.mj_jacDot(m,d,A[:3],A[3:],d.xpos[h],h)
        out[k,i,:3]=d.xpos[h];out[k,i,3:7]=d.xquat[h];out[k,i,7:13]=J@vel[k];out[k,i,13:]=J@acc[k]+A@vel[k]
 assert mx(m.jnt_stiffness[m.dof_jntid[ii]]-stiff4)==0
 check=dict(applied=mx(app[:,ii]-stiff4*u),age=ageerr,updates=mx(update-np.arange(1,len(q)+1)[:,None]),torque=mx(tau-cmd),warnings=watch[:,2].max(),projection=watch[:,3].max(),ctrl=mx(a('ctrl')[:,[i for i in range(m.nu) if 'act_base' in m.actuator(i).name]]),axis=str(m.jnt_axis[m.dof_jntid[ii[0]]].tolist()),model=sha(p/('model.mjb' if g else 'plant.mjb')),armLimit=0)
 ji=m.dof_jntid[15+21*np.arange(n)[:,None]+np.arange(6)];qj=q[:,m.jnt_qposadr[ji]];lo,hi=m.jnt_range[ji].transpose(2,0,1);check['armLimit']=int((((qj<lo)|(qj>hi))&m.jnt_limited[ji].astype(bool)).sum())
 data=dict(q=q,vel=vel,warm=warm,acc=acc,packet=packet,pose=pose,tw=tw,reach=reach,sq=sq,eq=eq,tau=tau,rate=rate,obs=obs,fd=fd,fc=fc,I=I,E=E,W=W,V=V,pos=(com-des[:,:3]-Rd@np.array([.02,0,.008]))*1000,theta=log(R@tr(Rd)),R=R,mount=mount,root=out,u=u,rbf=rbf,wt=wt,watch=watch)
 if not b:
    y=a('virt' if g else 'end');v=a('j' if g else 'after')
    data.update(z=np.stack([-K*y[:,:,:6],scale['V3']*np.array([12,8,8,3,3,3])*D*y[:,:,6:],a('x7'),a('w7'),a('w17'),v],3),mu=a('mu' if g else 'preInput'),T=a('trans'),add=a('add' if g else 'additional'))
 return data,check
def one(k):
 p,q=paths(k);g=jobs4[k][0].startswith('G');b=k.startswith('B');f=root/(k+'.npz')
 x,c=extract(p,g,b);np.savez(f,**x);(root/(k+'.json')).write_text(json.dumps(c,default=lambda x:x.item()))
 print(k,c['applied'],c['torque'],c['ctrl'],flush=True)
def base4(k):
 _,p=paths(k);x,c=extract(p,jobs4[k][0].startswith('G'),k.startswith('B'));np.savez(root/(k+'zero.npz'),**x)
def baseline(k):return ('BG' if k=='BG' else 'B1' if k.startswith('B') else 'G1x' if k.startswith('G') else k if k.startswith('D') else 'P1')
if __name__=='__main__':
 batch(one,list(jobs4),5);batch(base4,sorted(set(map(baseline,jobs4))),4)
