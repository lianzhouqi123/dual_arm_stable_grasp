"""Printed Chen structure with the explicitly audited Eq38/43 velocity interpretation.

NO Primary, RBF, global realtime grasp projector, weld force, base motor or QP.
"""
import numpy as np
from .geometry import coupled_dynamics,move,chart,A


def sig(x,p):
    x=np.asarray(x);return np.sign(x)*np.abs(x)**p


def positive_adapt(value,drive,p,dt):
    # Positive monotone backward Euler leakage, explicit nonnegative adaptation.
    rhs=value+dt*p['rho0']*np.abs(drive)
    lo=np.zeros_like(rhs);hi=rhs.copy()
    for _ in range(36):
        mid=(lo+hi)/2
        f=mid+dt*(p['rho1']*mid**.5+p['rho2']*mid**1.2)-rhs
        hi=np.where(f>=0,mid,hi);lo=np.where(f<0,mid,lo)
    return (lo+hi)/2


class Bus:
    def __init__(self,period=2,delay=1):
        self.period,self.delay=period,delay;self.queue=[];self.latest=[None,None];self.events=[]
    def receive(self,tick):
        rest=[]
        for arrival,sender,p in self.queue:
            if arrival<=tick:
                assert p['tick']<=tick-self.delay
                self.latest[1-sender]=p
            else:rest.append((arrival,sender,p))
        self.queue=rest
    def publish(self,tick,time,packets):
        if tick%self.period:return
        for sender,values in enumerate(packets):
            packet={k:np.asarray(v,dtype=float).copy() for k,v in values.items()}
            for a in packet.values():a.setflags(write=False)
            packet.update(tick=tick,stamp=time,sender=sender)
            nbytes=sum(v.nbytes for v in packet.values() if isinstance(v,np.ndarray))+24
            self.queue.append((tick+self.delay,sender,packet))
            self.events.append(dict(tick=tick,stamp=time,arrival_tick=tick+self.delay,
                                    sender=sender,receiver=1-sender,payload_bytes=nbytes))
    def peer(self,i):return self.latest[i]
    def age(self,i,t):return -1. if self.latest[i] is None else float(t-self.latest[i]['stamp'])


class Node:
    def __init__(self,i,p,initial_object,force_refresh=False):
        self.i,self.p=i,p
        self.phat=chart(initial_object);self.vhat=np.zeros(6)
        self.e1I=np.zeros(6);self.e2I=np.zeros(6);self.phi1=np.zeros(6);self.phi2=np.zeros(6)
        self.zeta=np.zeros(6);self.internal_integral=np.zeros(6)
        self.vsigma=np.zeros(6);self.vd=np.zeros(6)
        self.lambda3=np.full(6,p['lambda3_initial']);self.lambda5=np.full(6,p['lambda5_initial'])
        self.Gamma=float(p['Gamma_initial']);self.held=np.zeros(6);self.seeded=False
        self.last_request=np.zeros(6);self.last_extra=None;self.updates=[];self.calculation_ticks=[]
        self.force_refresh=bool(force_refresh)
    def estimate(self,peer,leader):
        p=self.p
        phi=np.zeros(6);psi=np.zeros(6)
        if peer is not None:
            phi+=self.phat-peer['phat'];psi+=self.vhat-peer['vhat']
        if self.i==0:
            assert leader is not None
            phi+=self.phat-leader[0];psi+=self.vhat-leader[1]
        else:assert leader is None,'follower must never receive direct desired source'
        dp=-p['kx1']*(sig(phi,p['omega1'])+sig(phi,p['omega2']))-p['kx2']*sig(phi,p['omega3'])
        dv=-p['kv1']*(sig(psi,p['omega1'])+sig(psi,p['omega2']))-p['kv2']*sig(psi,p['omega3'])
        return dp,dv,phi,psi
    def calculate(self,tick,t,dyn,contact,peer,leader,disable_motion=False,disable_internal=False):
        p=self.p;dt=p['controller_dt'];rate=p['rate_scale']
        x,dx=dyn['x'],dyn['dx']
        if not self.seeded:
            # Each follower initial pose is reconstructed from its OWN physical
            # EEF/grasp. Its desired trajectory state arrives only via packets.
            if self.i==0:
                self.phat=leader[0].copy();self.vhat=leader[1].copy()
            self.phi1=dx.copy();self.vsigma=dx.copy();self.vd=p['lambda4']*dx
            self.seeded=True
        dp,dv,errp,errv=self.estimate(peer,leader)
        own=move(contact,dyn['eef_point'],dyn['pose'][:3])
        remote=np.zeros(6) if peer is None else move(peer['force_ref'],peer['reference_point'],dyn['pose'][:3])
        # At first undelivered packet use no invented peer wrench. The resulting
        # temporary missing-load estimate is logged; subsequent feedback uses ZOH.
        internal=own-.5*(own+remote)
        desired=np.asarray(p['desired_internal'])
        delta=desired-internal
        internal_dot=p['KI1']*sig(delta,p['alpha_I_low'])+p['KI2']*sig(delta,p['alpha_I_high'])
        internal_command=desired+self.internal_integral
        tauI=dyn['wrench_map']@internal_command
        e1=x-self.phat;S1=e1+self.e1I
        gposition=rate*np.asarray(p['Kp'])*(sig(e1,.5)+sig(e1,1.2))
        chi=-rate*np.asarray(p['kp'])*(sig(S1,.5)+sig(S1,1.2))+dp-gposition
        xi=self.phi1-chi
        kp1=rate*np.asarray(p['Kphi']);kp2=rate**2*np.asarray(p['Kphi']);kp3=np.asarray(p['Kphi'])
        phi1dot=self.phi2-kp1*(sig(xi,.5)+kp3*sig(xi,1.5))
        phi2dot=-kp2*(1.5*kp3**2*sig(xi,2)+2*kp3*xi+.5*np.sign(xi))
        zdot=self.phi1-chi-p['k_zeta1']*sig(self.zeta,.5)-p['k_zeta2']*sig(self.zeta,1.2)-p['k_zeta3']*self.zeta
        # Adapted interpretation of inconsistent (38)/(39)/(43), disclosed.
        e2=dx-self.phi1-self.zeta;S2=e2+self.e2I
        gvelocity=rate*np.asarray(p['Kv'])*(sig(e2,.5)+sig(e2,1.2))
        aeq=phi1dot+zdot-gvelocity
        arob=-rate*np.asarray(p['Kr'])*(sig(S2,.5)+sig(S2,1.2))
        fhat=self.vd-p['lambda4']*dx
        taueq=dyn['hbar']+dyn['Mbar']@aeq
        taur=dyn['Mbar']@arob
        tau_est=fhat.copy()
        motion=taueq+taur+tau_est
        request=(np.zeros(6) if disable_motion else motion)+(np.zeros(6) if disable_internal else tauI)
        ze=self.held-request
        bracket=p['delta1']*np.linalg.norm(S2)+p['delta2']-np.linalg.norm(ze)
        condition=p['gamma1']*bracket+self.Gamma
        gamma_before=self.Gamma
        threshold_before=p['delta1']*np.linalg.norm(S2)+p['delta2']+gamma_before/p['gamma1']
        native_event=(not self.calculation_ticks) or condition<=0
        event=native_event or self.force_refresh
        oldheld=self.held.copy()
        if event:
            self.held=request.copy();self.updates.append(dict(tick=tick,time_s=t,joints=list(range(6))))
        # Eq52 uses the actually refreshed held input at a triggering instant.
        event_error=self.held-request
        event_bracket=p['delta1']*np.linalg.norm(S2)+p['delta2']-np.linalg.norm(event_error)
        gd=-p['event_rho1']*self.Gamma**((p['event_alpha1']+1)/2)-p['event_rho2']*self.Gamma**((p['event_alpha2']+1)/2)+p['gamma2']*np.linalg.norm(S2)*event_bracket
        next_gamma=self.Gamma+dt*gd
        if not np.isfinite(next_gamma) or next_gamma<0:raise RuntimeError('dynamic event Gamma lost sampled positivity')
        Ssigma=dx-self.vsigma
        varsigma=self.lambda3*np.sign(Ssigma)
        # Printed Eqs21/23 exactly; no sign repair, no uncommunicated force truth.
        accel_est=np.linalg.solve(dyn['Mbar'],self.held-dyn['hbar']-fhat)
        vsdot=accel_est+p['lambda1']*sig(Ssigma,.5)+p['lambda2']*sig(Ssigma,1.2)+varsigma
        vddot=p['lambda4']*accel_est+p['lambda1']*sig(varsigma,.5)+p['lambda2']*sig(varsigma,1.2)+self.lambda5*np.sign(varsigma)
        old_state=dict(phat=self.phat.copy(),vhat=self.vhat.copy(),e1I=self.e1I.copy(),e2I=self.e2I.copy(),
            phi1=self.phi1.copy(),phi2=self.phi2.copy(),zeta=self.zeta.copy(),internal_integral=self.internal_integral.copy(),
            vsigma=self.vsigma.copy(),vd=self.vd.copy(),lambda3=self.lambda3.copy(),lambda5=self.lambda5.copy())
        self.phat+=dt*dp;self.vhat+=dt*dv
        self.e1I+=dt*gposition;self.e2I+=dt*gvelocity
        self.phi1+=dt*phi1dot;self.phi2+=dt*phi2dot;self.zeta+=dt*zdot
        self.internal_integral+=dt*internal_dot
        self.vsigma+=dt*vsdot;self.vd+=dt*vddot
        self.lambda3=positive_adapt(self.lambda3,Ssigma,p,dt);self.lambda5=positive_adapt(self.lambda5,varsigma,p,dt)
        self.Gamma=next_gamma
        for value in (self.phat,self.vhat,self.e1I,self.e2I,self.phi1,self.phi2,self.zeta,self.internal_integral,self.vsigma,self.vd,self.lambda3,self.lambda5):
            if not np.isfinite(value).all():raise RuntimeError('Chen integrated state nonfinite')
        self.calculation_ticks.append(tick);self.last_request=request.copy()
        extra=dict(**old_state,reference_derivative=dp,reference_velocity_derivative=dv,reference_error_graph=errp,
            velocity_error_graph=errv,estimated_internal=internal,desired_internal=desired,internal_error=delta,
            internal_derivative=internal_dot,force_at_reference=own,peer_force_at_reference=remote,
            e1=e1,S1=S1,virtual_chi=chi,command_filter_error=xi,command_filter_derivative=phi1dot,
            zeta_derivative=zdot,e2=e2,S2=S2,aeq=aeq,arob=arob,
            disturbance_hat=fhat,disturbance_sliding=Ssigma,equivalent_injection=varsigma,
            tau_nominal_bias=dyn['hbar'],tau_equivalent=taueq,tau_robust=taur,tau_disturbance=tau_est,
            tau_motion=motion,tau_internal=tauI,tau_request=request,tau_held=self.held.copy(),
            tau_computed_full=motion+tauI,native_event_condition_triggered=native_event,
            event_forced_open=self.force_refresh,event_forced_only=bool(self.force_refresh and not native_event),
            event_threshold=threshold_before,event_Gamma_before=gamma_before,
            previous_held=oldheld,event_triggered=event,event_error=event_error,event_condition=condition,
            event_Gamma=self.Gamma,event_Gamma_derivative=gd,actual_object_chart=x,actual_object_chart_velocity=dx,
            local_object_pose=dyn['pose'],Mbar=dyn['Mbar'],hbar=dyn['hbar'],mapping_B=dyn['B'],
            nominal_arm_bias=dyn['arm_bias'],nominal_arm_curvature=dyn['arm_curvature'],nominal_payload_bias=dyn['payload_bias'],
            base_twist_drift=dyn['drift'],base_drift_derivative=dyn['drift_dot'],Jdot=dyn['jdot'],
            arm_J_sigma_min=dyn['sigma_min'],Mbar_sigma_min=dyn['Mbar_sigma_min'])
        self.last_extra=extra
        return self.held.copy(),extra,dict(phat=self.phat.copy(),vhat=self.vhat.copy(),force_ref=own,
            reference_point=dyn['pose'][:3].copy())


class ChenAdapted:
    def __init__(self,p,sched,calibration,local,disable_motion=False,disable_internal=False,force_refresh=False):
        self.p=p;self.sched=sched;self.grasps=np.asarray(calibration['grasps']);self.nominal=calibration['raw_payload']
        self.bus=Bus(p['communication_period_ticks'],p['communication_latency_ticks'])
        self.old=[None,None];self.nodes=[];self.last_tau=np.zeros(12);self.last_extra=None
        self.disable_motion=disable_motion;self.disable_internal=disable_internal
        for i in range(2):
            d,_=coupled_dynamics(i,local,self.grasps[i],self.nominal,None,p['controller_dt'])
            self.nodes.append(Node(i,p,d['pose'],force_refresh=force_refresh))
    def step(self,t,tick,local):
        self.bus.receive(tick)
        calculated=tick%2==0
        if calculated:
            rows=[];packets=[];tau=[]
            for i in range(2):
                dyn,self.old[i]=coupled_dynamics(i,local,self.grasps[i],self.nominal,self.old[i],self.p['controller_dt'])
                dyn['eef_point']=local['poses'][i,:3]
                leader=None
                if i==0:
                    xdes=chart(self.sched['desired_pose'][tick]);dxdes=np.linalg.solve(A(xdes),self.sched['desired_twist'][tick])
                    leader=(xdes,dxdes)
                ti,ei,pi=self.nodes[i].calculate(tick,t,dyn,local['contact'][i],self.bus.peer(i),leader,self.disable_motion,self.disable_internal)
                tau.append(ti);rows.append(ei);packets.append(pi)
            self.bus.publish(tick,t,packets)
            extra={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
            self.last_tau=np.asarray(tau).reshape(12);self.last_extra=extra
        extra={k:np.asarray(v).copy() for k,v in self.last_extra.items()}
        extra['local_calculated']=np.array([calculated]*2)
        extra['local_event_checked']=np.array([calculated]*2)
        if not calculated:
            extra['event_triggered']=np.zeros(2,dtype=bool)
            extra['native_event_condition_triggered']=np.zeros(2,dtype=bool)
            extra['event_forced_only']=np.zeros(2,dtype=bool)
        extra['peer_age_s']=np.array([self.bus.age(i,t) for i in range(2)])
        extra['physical_step_tick']=tick
        return self.last_tau.copy(),extra
