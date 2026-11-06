"""Static exportable plots; historical series end at their actual endpoint."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import OUT,C6


def main():
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    series={}
    for s in ['S1','S2']:
        for m in ['C0','C1','C3']:
            series[s,m]=dict(np.load(C6/f'short_windows/{s}/{m}/trajectory.npz'))
        series[s,'Derived']=dict(np.load(OUT/f'short_windows/{s}/C3-DERIVED/trajectory.npz'))
    labels={'C0':'C0 Position-only (C6, 250 ms)','C1':'C1 Internal-only (C6, 250 ms)',
        'C3':'C3 Printed Eq22 (C6, 250 ms)','Derived':'C3 Derived Eq22 (C7, 1 s)'}
    colors={'C0':'gray','C1':'#258535','C3':'#d87714','Derived':'#1253aa'}
    def draw(ax,s,fn,unit,limit=None):
        for m in labels:
            z=series[s,m];n=len(z['time']) if limit is None else min(limit,len(z['time']))
            ax.plot(np.arange(n)*.001,fn(z)[:n],label=labels[m],color=colors[m],lw=1.2)
        ax.set(xlabel='Elapsed time (s)',ylabel=unit);ax.grid(alpha=.25)
    def save(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=180);fig.savefig(dest/(name+'.pdf'));plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for i,s in enumerate(['S1','S2']):
        draw(axes[i,0],s,lambda z:np.linalg.norm(z['object_error'][:,:3],axis=1)*1000,'Position error (mm)')
        draw(axes[i,1],s,lambda z:np.rad2deg(np.linalg.norm(z['object_error'][:,3:],axis=1)),'Orientation error (deg)')
        axes[i,0].axhline(3,color='black',ls=':',lw=.8);axes[i,1].axhline(2,color='black',ls=':',lw=.8)
        for a in axes[i]:a.set_title(s+'; C6 traces stop at 250 ms')
    axes[0,0].legend(fontsize=8);save(fig,'payload_tracking_1s')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,s in enumerate(['S1','S2']):
        for j,(key,k,scale,unit) in enumerate([('external_displacement',2,1000,'External offset z (mm)'),
            ('external_reference_twist',2,1,'Reference vz (m/s)'),('external_reference_acceleration',2,1,'Reference az (m/s2)')]):
            draw(axes[i,j],s,lambda z,key=key,k=k,scale=scale:z[key][:,k]*scale,unit,250)
            axes[i,j].set_title(s+'; strictly matched first 250 ms')
    axes[0,0].legend(fontsize=7);save(fig,'external_matched250ms')
    for s in ['S1','S2']:
        fig,axes=plt.subplots(4,3,figsize=(14,11))
        for k,ax in enumerate(axes.ravel()):
            draw(ax,s,lambda z,k=k:z['F_I_phys'][:,k],('N' if k%6<3 else 'Nm'))
            ax.set_title(f'{s} arm {k//6+1}, '+['Fx','Fy','Fz','Tx','Ty','Tz'][k%6])
        axes[0,0].legend(fontsize=7);save(fig,'physical_internal_12d_'+s)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,s in enumerate(['S1','S2']):
        draw(axes[i,0],s,lambda z:abs(z['tau_applied']).max(axis=1),'Peak applied torque (Nm)')
        draw(axes[i,1],s,lambda z:abs(z['applied_rate']).max(axis=1),'Peak torque rate (Nm/s)')
        axes[i,1].set_yscale('symlog',linthresh=10)
        draw(axes[i,2],s,lambda z:abs(z['clik_ddq']).max(axis=(1,2)),'Peak CLIK acceleration (rad/s2)')
        for ax in axes[i]:ax.set_title(s)
    axes[0,0].legend(fontsize=7);save(fig,'execution_cost_1s')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,s in enumerate(['S1','S2']):
        z=series[s,'Derived'];t=np.arange(len(z['time']))*.001
        a=axes[i,0];a.plot(t,z['external_elastic_acceleration_world'][:,2],label='Elastic-only az contribution')
        a.plot(t,z['external_reference_acceleration'][:,2],label='Total reference az',alpha=.7)
        a.set(ylabel='m/s2',title=s+'; sum includes wrench, gravity, damping, FF')
        a=axes[i,1]
        a.plot(t,z['external_displacement'][:,2]*1000,label='External COM offset')
        for arm in range(2):a.plot(t,z['internal_displacement'][:,arm,2]*1000,label=f'Internal EEF {arm+1} offset')
        a.set(ylabel='mm',title=s+'; distinct external/internal states')
        a=axes[i,2]
        for k in range(3):a.plot(t,np.rad2deg(z['object_error'][:,3+k]),label=['Rx','Ry','Rz'][k])
        a.set(ylabel='deg',title=s+'; actual payload rotation error')
        for a in axes[i]:a.set_xlabel('Elapsed time (s)');a.grid(alpha=.25);a.legend(fontsize=7)
    save(fig,'restoring_and_reference_chain')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    z=series['S2','Derived'];t=np.arange(len(z['time']))*.001
    components=z['external_acceleration_components_body'];names=['spring','gravity-contact','Coriolis','AM b','relative damping']
    for k,ax in enumerate(axes.ravel()):
        for j,name in enumerate(names):ax.plot(t,components[:,j,k],label=name,lw=1)
        ax.plot(t,z['external_body_acceleration'][:,k],label='sum',color='black',ls='--',lw=.8)
        ax.set(xlabel='Elapsed time (s)',ylabel='m/s2' if k<3 else 'rad/s2',title='S2 body '+['x','y','z','Rx','Ry','Rz'][k]);ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7);save(fig,'external_acceleration_components_S2')
    print('Saved seven figures, PNG and PDF')


if __name__=='__main__':main()
