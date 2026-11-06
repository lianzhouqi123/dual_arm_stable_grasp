"""Execute gated stages once; never resume a failed physical qualification."""
from .common import *


def main():
    from .qualification import main as qualification
    from .software_checks import run as checks
    from .physical import static,short,transition,task
    from .evaluate import load,governor_metrics
    from .report import generate
    qualification()
    if not all(read('GATE_RESULTS.json')['gates'][f'G{i}']['passed'] for i in range(1,6)):
        generate();return
    if not checks()['passed']:generate();return
    with configured():
        for name,operation in (('static',static),('short',short),('transition17',transition),
                               ('T1_FULL_CONTROL',lambda:task('T1_FULL_CONTROL')),('T0_PRIMARY_ONLY',lambda:task('T0_PRIMARY_ONLY'))):
            result=operation()
            if not result['completed']:break
            if name in ('transition17','T1_FULL_CONTROL'):
                z=load(OUT/name/'RAW.npz');safety=governor_metrics(z)
                # Enforce the preregistered authority criterion before granting
                # complete-method success or starting the next task.
                if not safety['control_authority_pass']:
                    gate(3,False,dict(reason='governed reference authority lost',metrics=safety));break
    if (OUT/'transition17/FIRST_FAILURE.pkl.gz').exists():
        from .rejection_audit import run
        run()
    generate()


if __name__=='__main__':main()
