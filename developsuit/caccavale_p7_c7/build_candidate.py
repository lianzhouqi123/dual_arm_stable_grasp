"""Build one minimal C6 copy only after the independent math gate passes."""
import ast,difflib,json
from .common import *


def main():
    gate=json.loads((OUT/'EQ22_MATH_TESTS.json').read_text());assert gate['passed']
    old=(C6CODE/'controller.py').read_text();oldtree=ast.parse(old)
    # Preserve every other function/class exactly; explicit mode selection
    # occurs only inside External. The printed branch delegates to frozen C6.
    start=next(n.lineno for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name=='external_acceleration')
    lines=old.splitlines(keepends=True)
    docstart=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name=='external_acceleration')
    first=docstart.body[0];doc_end=first.end_lineno
    end=docstart.end_lineno
    body=''.join(lines[doc_end:end])
    body=body.replace('    # Literal signs: minus h, minus C v, minus g, minus elastic after solving.\n',
        '    # Unique D/T elimination: plus C v, plus g and plus elastic in acceleration.\n')
    replacements={
        'right=-h-C@v-g+A@M@dotvd+D@vd':'right=-h+C@v+g+A@M@dotvd+D@vd',
        'right-D@v-er':'right-D@v+er',
        'D@(v+DT*body)+er-right':'D@(v+DT*body)-er-right'}
    for a,b in replacements.items():assert a in body;body=body.replace(a,b)
    header='''def external_acceleration(state,desired,common,parameters):
    """One equation-consistent mode; C6 numerical realization unchanged.

    he remains robot-on-object at COM; DeltaV remains desired-reference.
    Continuous-source and implicit-D executed accelerations are both logged.
    No claim is made about the authors' unavailable experimental software.
    """
    equation=parameters.get('external_equation_mode','printed')
    if equation=='printed':
        return printed_external_acceleration(state,desired,common,parameters)
    if equation!='derived_consistent':raise ValueError('Unrecognized external equation mode')
'''
    modified=''.join(lines[:start-1])+header+body+''.join(lines[end:])
    modified=modified.replace('from scipy.linalg import null_space\n',
        'from scipy.linalg import null_space\nfrom developsuit.caccavale_2008.controller import external_acceleration as printed_external_acceleration\n')
    # Replace module provenance docstring, not any controller function/class.
    tree=ast.parse(modified);d=tree.body[0]
    mlines=modified.splitlines(keepends=True)
    modified='"""C7 Equation-Consistent Adapted Baseline; only External differs from C6."""\n'+''.join(mlines[d.end_lineno:])
    target=CODE/'controller.py'
    if target.exists():assert target.read_text()==modified,'Do not silently replace a built candidate'
    else:target.write_text(modified)
    newtree=ast.parse(modified)
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a=functions(oldtree);b=functions(newtree);unchanged={k:a[k]==b[k] for k in a if k!='external_acceleration'}
    assert all(unchanged.values()) and set(a)==set(b)
    diff=''.join(difflib.unified_diff(old.splitlines(True),modified.splitlines(True),fromfile='C6_frozen/controller.py',tofile='C7/controller.py'))
    (OUT/'CONTROLLER_SOURCE.diff').write_text(diff)
    write_json(OUT/'CONTROLLER_DIFF_AUDIT.json',dict(passed=True,math_gate_completed_before_candidate=True,
        all_non_external_functions_and_classes_AST_identical=unchanged,
        only_changed_control_function='external_acceleration',external_mode_values=['printed','derived_consistent'],
        printed_branch='delegates to unmodified C6 external_acceleration',
        C6_source_sha256=sha(C6CODE/'controller.py'),C7_source_sha256=sha(target),
        dynamic_performance_switching=False,PID_Internal_CLIK_geometric_stiffness_grasp_integrator_not_changed=True))
    freeze=OUT/'SOURCE_AND_PARAMETER_FREEZE.json'
    record=dict(created_at=now(),variant_name='Caccavale 2008 — Equation-Consistent Adapted Baseline',
        single_candidate=True,equation_mode='derived_consistent',parameters=parameters(),
        C6_parameter_record=str((C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json').relative_to(ROOT)),
        C6_parameter_record_sha256=sha(C6/'PARAMETERS_FROZEN_BEFORE_PHYSICS.json'),
        all_C6_parameter_fields_unchanged=True,only_added_parameter_key='external_equation_mode',
        legacy_external_source_metadata='C6 external_source string preserved for provenance; selected behavior is exclusively external_equation_mode',
        source={str((CODE/'controller.py').relative_to(ROOT)):sha(CODE/'controller.py')},
        gains_or_integrator_changes=False,physical_dt_s=DT,strict_original_torque_bound_Nm=80.,
        no_parameter_search=True,author_experimental_software_form_not_confirmed=True)
    if freeze.exists():assert json.loads(freeze.read_text())['source']==record['source']
    else:write_json(freeze,record)
    print('Single candidate built; all other functions/classes AST identical',len(unchanged))


if __name__=='__main__':main()
