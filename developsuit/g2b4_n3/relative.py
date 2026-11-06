"""Inject governance before the original Relative P/D and feedforward code."""
import ast
import inspect
import textwrap
import numpy as np
from developsuit.g2b_n3.relative import CoordinatedReference
from developsuit.controllers.relative_admittance_reference import motion_jets,from_common
from .governor import CausalRelativeReferenceGovernor
from .common import hf_parameters


def effective_sample():
    source=textwrap.dedent(inspect.getsource(CoordinatedReference.sample));tree=ast.parse(source)
    body=tree.body[0].body;locations=[i for i,s in enumerate(body) if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) and s.targets[0].id=='ref']
    assert len(locations)==1
    i=locations[0]
    body[i+1:i+1]=ast.parse('raw_ref=ref.copy()\nref=self.governor.sample(ref,tick,lambda jet:self.map_local(jet,R,omega,alpha))').body
    assert isinstance(body[-1],ast.Return)
    value=body.pop().value
    body.append(ast.Assign(targets=[ast.Name(id='result',ctx=ast.Store())],value=value))
    body.extend(ast.parse("result.update(raw_relative_reference_jet=raw_ref,governor=self.governor.last_diagnostic)\nreturn result").body)
    ast.fix_missing_locations(tree);namespace=dict(CoordinatedReference.sample.__globals__)
    exec(compile(tree,__file__+':sample','exec'),namespace)
    return namespace['sample'],dict(original=source,effective=ast.unparse(tree),
        change='one ref assignment inserted before original error/P/D/feedforward/owned mapping/projection; no other arithmetic reordered')


class GovernedReference(CoordinatedReference):
    sample,source_record=effective_sample()

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.projection!='legacy_eef':raise ValueError('LEGACY_EEF required')
        self.governor=CausalRelativeReferenceGovernor(self.n,hf_parameters())

    def map_local(self,modal,R,omega,alpha):
        owned=np.einsum('ia,jak->ijk',self.H,modal);result=[]
        for i in range(self.n):
            _,inverse=motion_jets(R,omega,alpha,self.grasps[i,:3]-self.com)
            result.append(from_common(*owned[i],inverse))
        return np.asarray(result)
