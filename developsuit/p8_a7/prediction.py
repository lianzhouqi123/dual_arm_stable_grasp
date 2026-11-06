"""Offline current-vs-predicted Relative state; never feeds peer truth back."""
import numpy as np
from scipy.spatial.transform import Rotation
from developsuit.p8_a6.reference import actual_departure
from developsuit.p8_a5.kinematics import motion_jets
from developsuit.p4_s3b.common import f,demo


def audit(z):
    calibration=f._load_calibration(demo.CALIBRATION_PATH)
    g=np.asarray(calibration['grasps']);com=np.asarray(calibration['com']);current=[]
    for t in range(len(z['time'])):
        R=Rotation.from_quat(z['desired_pose'][t,[4,5,6,3]]).as_matrix();pair=[]
        for arm in range(2):
            T,_=motion_jets(R,z['nominal_eef_twist'][t,arm,3:],z['nominal_eef_acceleration'][t,arm,3:],g[arm,:3]-com)
            pair.append(actual_departure(z['exec_actual_pose'][t,arm],z['exec_actual_twist'][t,arm],
                z['nominal_eef_pose'][t,arm],z['nominal_eef_twist'][t,arm],T))
        current.append((pair[0]-pair[1])/np.sqrt(2))
    current=np.asarray(current);predicted=z['exec_REF_relative_actual_jet'];delta=predicted-current
    omega=2*np.pi*2.5
    predicted_servo=-2*omega*predicted[:,1]-omega**2*predicted[:,0]
    current_servo=-2*omega*current[:,1]-omega**2*current[:,0]
    error_servo=predicted_servo-current_servo
    sync=(z['global_index']-8500)%10==0
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    blocks={}
    for name,section in (('translation',slice(0,3)),('rotation',slice(3,6))):
        blocks[name]=dict(predicted_feedback_RMS=rms(predicted_servo[:,section]),
            current_feedback_RMS=rms(current_servo[:,section]),difference_RMS=rms(error_servo[:,section]),
            difference_over_predicted_norm=float(np.linalg.norm(error_servo[:,section])/max(np.linalg.norm(predicted_servo[:,section]),1e-30)))
    return dict(current_relative_jet_axis_RMS=np.sqrt(np.mean(current*current,axis=0)),
        current_relative_jet_axis_mean=np.mean(current,axis=0),current_relative_jet_axis_std=np.std(current,axis=0),
        prediction_error_jet_axis_RMS=np.sqrt(np.mean(delta*delta,axis=0)),
        sync_current_prediction_peak=float(np.max(abs(delta[sync]))),
        predicted_feedback_RMS=rms(predicted_servo),fresh_current_feedback_RMS=rms(current_servo),
        prediction_feedback_difference_RMS=rms(error_servo),
        difference_over_predicted_feedback_norm=float(np.linalg.norm(error_servo)/max(np.linalg.norm(predicted_servo),1e-30)),
        difference_over_current_feedback_norm=float(np.linalg.norm(error_servo)/max(np.linalg.norm(current_servo),1e-30)),
        physical_unit_blocks=blocks,
        scope='Offline recomputation from two recorded own local states using the exact production Relative definition. No fresh peer state was used online and no prediction variant is simulated; this quantifies predictor contribution, not its counterfactual JI benefit.')
