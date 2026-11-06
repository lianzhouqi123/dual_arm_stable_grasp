"""Fresh-directory reproduction of the qualified interfaces and actual rejection.

Reproduces the corrected14-step trial, not the discarded harness-scope error.
Never continues physics beyond the first rejected reference candidate.
"""
import json
from .common import *

def main():
    assert not OUT.exists(),'set G2B7_OUT to a new directory; never overwrite an experiment'
    OUT.mkdir(parents=True)
    before={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts and not p.is_relative_to(OUT)}
    write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=before,count=len(before)))
    pdf=Path('/home/yinwz4/文档/mypaper.pdf');write(OUT/'PAPER_PROTECTION.json',dict(path=str(pdf),before_sha256=sha(pdf)))
    prepare()
    from .qualification import run as qualify
    qualify()
    from .physical import freeze_baseline_costs,segment
    from .runtime import n2_from_archive
    from developsuit.g2br0.common import configured as n2_configured
    freeze_baseline_costs()
    source={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob('*.py')}
    record=dict(source=source,config=sha(OUT/'FROZEN_CONFIG.json'),gates=sha(OUT/'PREREGISTERED_GATES.json'))
    write(OUT/'FROZEN_BEFORE_PHYSICS.json',record)
    write(OUT/'CORRECTED_HARNESS_BEFORE_PHYSICS.json',dict(source=source,control_and_limits_still_frozen=True))
    with n2_configured():
        rt,schedule,_=n2_from_archive();np.savez_compressed(OUT/'N2_TASK_SCHEDULE.npz',**schedule)
        result=segment(rt,'N2_S3_STATIC_CORRECTED',schedule,8500,9000)
    gate(6,result['completed'],'fresh corrected static reproduction')
    assert not result['completed'],'unexpected different outcome: do not automatically launch later stages'
    from .rejection import run as reject
    # This reconstruction reads the preserved original experiment's first
    # harness attempt count only in its metadata, so do not reuse that count.
    evidence=reject();evidence.update(first_validation_harness_attempt_steps=0,total_new_physical_steps=result['physical_steps'])
    write(OUT/'REJECTION_AUDIT.json',evidence)
    after={name:sha(ROOT/name) for name in before};assert before==after
    write(OUT/'PROTECTED_FILES_HASHES.json',dict(before=before,after=after,count=len(before),unchanged=True,differences=[]));gate(12,True,'all original hashes unchanged')
    write(OUT/'REPRODUCED_SUMMARY.json',dict(classification='G2B7-N2-PHYSICAL-FAIL',actual=result,
        extra_harness_scope_error_attempt_repeated=False,physical_steps=result['physical_steps'],all_later_physics='NOT_RUN'))
    print('Fresh corrected trial reproduced; physical steps',result['physical_steps'],flush=True)

if __name__=='__main__':main()
