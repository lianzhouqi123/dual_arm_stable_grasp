"""Historical NONCOMPLIANT Observer, evaluation only; never production imports."""
from pathlib import Path
from developsuit.runtime import local_fullband_plant as f

SOURCE = f.ROOT/'results/p4_s2_strict_comm100_local_reach_filter_v1/runtime_source/developsuit/runtime/local_fullband_plant.py'


def load_legacy_class():
    text=SOURCE.read_text()
    start=text.index('class NominalWrenchEstimator:')
    end=text.index('\ndef _validate_rbf_v3_configuration',start)
    namespace=dict(vars(f))
    exec(compile(text[start:end],str(SOURCE),'exec'),namespace)
    return namespace['NominalWrenchEstimator']
