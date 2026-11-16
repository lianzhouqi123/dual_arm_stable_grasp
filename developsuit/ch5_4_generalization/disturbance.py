"""Generalize the existing causal 5.3 generator, without any controller feedback."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz, welch
from .configuration import SEED, DT

STD = np.array([.01,.01,.01,.004,.004,.005])

def generate(n, *, count=6000, start_s=26.):
    warmup=2000
    sos=butter(2,10.,fs=1/DT,output='sos')
    impulse=np.zeros(warmup); impulse[0]=1
    gain=np.sqrt(np.sum(sosfilt(sos,impulse)**2)); input_std=STD/gain
    raw=np.empty((count,n,6)); filtered=np.empty_like(raw); states=[]; keys=[]
    for i,robot in enumerate(np.random.SeedSequence(SEED).spawn(n)):
        past_seed, phase_seed=robot.spawn(2)
        past=np.random.default_rng(past_seed).standard_normal((warmup,6))*input_std
        _,state=sosfilt(sos,past,axis=0,zi=np.zeros((len(sos),2,6)))
        raw[:,i]=np.random.default_rng(phase_seed).standard_normal((count,6))
        filtered[:,i],_=sosfilt(sos,raw[:,i]*input_std,axis=0,zi=state)
        states.append(state); keys.append(phase_seed.spawn_key)
    before=filtered.copy(); calibration=np.ones((n,6)); calibration[:,:3]=.01/np.std(filtered[:,:,:3],axis=0)
    filtered*=calibration[None]
    index=np.arange(count); phase=np.minimum(np.clip(index*DT/.5,0,1),np.clip((count-1-index)*DT/.5,0,1))
    envelope=phase**3*(10-15*phase+6*phase**2)
    clipped=np.clip(filtered,-3*STD,3*STD); injected=clipped*envelope[:,None,None]
    freq,psd=welch(filtered,fs=1/DT,nperseg=2000,noverlap=1000,axis=0)
    return dict(time=start_s+index*DT, raw_white=raw,raw_input=raw*input_std,filtered_before_calibration=before,
        filtered=filtered,clipped=clipped,injected=injected,envelope=envelope,filter_sos=sos,
        initial_filter_state=np.array(states),phase_stream_spawn_keys=np.array(keys),seed=SEED,
        robot_id=np.arange(n),axis_names=np.array(['x','y','z','Rx','Ry','Rz']),dt_s=DT,cutoff_Hz=10.,filter_order=2,
        warmup_samples=warmup,input_std=input_std,target_std=STD,calibration=calibration,filter_white_rms_gain=gain,
        ramp_s=.5,clip_sigma=3.,frequency_Hz=freq,filtered_psd=psd,
        translation_robot_correlation=np.array([np.corrcoef(filtered[:,:,a].T) for a in range(3)]))

def audit(z):
    n=z['filtered'].shape[1]; rows=[]; f,h=sosfreqz(z['filter_sos'],worN=np.array([10.]),fs=1000)
    for i in range(n):
        for a,axis in enumerate(z['axis_names']):
            filt=z['filtered'][:,i,a]; injected=z['injected'][:,i,a]; plateau=z['envelope']==1
            psd=z['filtered_psd'][:,i,a]; freq=z['frequency_Hz']; total=np.trapezoid(psd,freq)
            rows.append(dict(robot=i+1,axis=str(axis),unit='m' if a<3 else 'rad',seed=int(z['seed']),
                phase_spawn_key=str(z['phase_stream_spawn_keys'][i].tolist()),
                cutoff_Hz=float(z['cutoff_Hz']),gain_at_cutoff_dB=float(20*np.log10(abs(h[0]))),
                raw_white_std=float(np.std(z['raw_white'][:,i,a])),raw_input_std=float(np.std(z['raw_input'][:,i,a])),
                before_calibration_std=float(np.std(z['filtered_before_calibration'][:,i,a])),
                calibration=float(z['calibration'][i,a]),filtered_steady_std=float(np.std(filt)),
                applied_stage_std=float(np.std(injected)),applied_stage_rms=float(np.sqrt(np.mean(injected**2))),
                applied_plateau_std=float(np.std(injected[plateau])),applied_peak=float(np.max(abs(injected))),
                clipped_fraction=float(np.mean(abs(filt)>3*z['target_std'][a])),
                envelope_rms=float(np.sqrt(np.mean(z['envelope']**2))),
                PSD_peak_Hz=float(freq[np.argmax(psd)]),PSD_power_above_10Hz_fraction=float(np.trapezoid(psd[freq>=10],freq[freq>=10])/total)))
    return rows
