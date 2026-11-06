"""Three explicit gain substitutions; original integration/REF1 code is reused."""
import ast
import copy
import inspect
import textwrap
from dataclasses import dataclass,asdict
import numpy as np
from developsuit.controllers.local_fullband_admittance_fast import FastFullBandCore
from developsuit.p8_a7.reference import RelativeReference
from developsuit.p8_a7.control import AblationAdapter


@dataclass(frozen=True)
class JointParameters:
    force_feedback_gain_multiplier:float=1.
    relative_position_gain_multiplier:float=1.
    relative_velocity_gain_multiplier:float=1.

    def __post_init__(self):
        if not all(np.isfinite(v) and v>0 for v in asdict(self).values()):raise ValueError('three multipliers must be finite and positive')

    def vector(self):return np.array(list(asdict(self).values()))


def specialize(function,kind):
    """Compile a private function with exactly the declared algebra edits.

    No production symbol/globals is modified. This keeps the original RK4,
    bounds, geometry, prediction and allocation literally in the call path.
    """
    source=textwrap.dedent(inspect.getsource(function));tree=ast.parse(source)
    found=0
    class Change(ast.NodeTransformer):
        def visit_Assign(self,node):
            nonlocal found
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id
                if kind=='force' and name=='force':
                    assert ast.unparse(node.value)=='self.gamma * p.input_sign * r'
                    found+=1
                    return ast.parse('force = self.gamma * self.joint_parameters.force_feedback_gain_multiplier * p.input_sign * r').body[0]
                if kind=='reference' and name=='feedback' and ast.unparse(node.value)=='2 * self.omega * error[1] + self.omega ** 2 * error[0]':
                    found+=1
                    return ast.parse('''velocity_feedback = self.joint_parameters.relative_velocity_gain_multiplier * (2 * self.omega) * error[1]
position_feedback = self.joint_parameters.relative_position_gain_multiplier * (self.omega ** 2) * error[0]
feedback = velocity_feedback + position_feedback''').body
            return self.generic_visit(node)
        def visit_Return(self,node):
            if kind=='reference' and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='dict':
                node.value.keywords.extend([ast.keyword(arg='relative_position_feedback',value=ast.Name(id='position_feedback',ctx=ast.Load())),
                    ast.keyword(arg='relative_velocity_feedback',value=ast.Name(id='velocity_feedback',ctx=ast.Load()))])
            return node
    tree=ast.fix_missing_locations(Change().visit(tree));assert found==1,(kind,found)
    namespace=dict(function.__globals__)
    exec(compile(tree,__file__+':'+kind,'exec'),namespace)
    result=namespace[function.__name__];result.__module__=__name__
    return result,dict(base_source=source,effective_source=ast.unparse(tree),substitutions=found)


class GainCore(FastFullBandCore):
    observe,source_record=specialize(FastFullBandCore.observe,'force')


class JointReference(RelativeReference):
    sample,source_record=specialize(RelativeReference.sample,'reference')
    def __init__(self,*args,joint_parameters,**kwargs):
        super().__init__(*args,**kwargs);self.joint_parameters=joint_parameters


class JointAdapter(AblationAdapter):
    def __init__(self,rt,parameters=JointParameters(),reference_state=None,treatment='C0'):
        super().__init__(rt,'V1');self.joint_parameters=parameters;self.treatment=treatment
        self.relative=JointReference(self.grasps,self.com,rt._natural_hz,joint_parameters=parameters)
        if reference_state:
            for key in ('epoch','ref','actual','packet'):setattr(self.relative,key,copy.deepcopy(reference_state[key]))
        for node in rt.hf_nodes:
            node.core.__class__=GainCore
            node.core.joint_parameters=parameters
        # x/v/a, last_input, lifecycle gamma and original parameters are kept.

    def arrays(self):
        out=super().arrays()
        before=np.array([n.core.gamma*n.parameters.input_sign*n.last['residual'] for n in self.rt.hf_nodes])
        out.update(force_input_before_multiplier=before,
            force_input_after_multiplier=np.array([n.last['force'] for n in self.rt.hf_nodes]),
            lifecycle_gamma=np.array([n.core.gamma for n in self.rt.hf_nodes]),joint_parameters=self.joint_parameters.vector())
        return out

    def state(self):
        return dict(super().state(),joint_parameters=asdict(self.joint_parameters),treatment=self.treatment)
