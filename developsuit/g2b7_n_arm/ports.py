"""State-dependent power-dual input at every original RK4 stage; raw path exact."""
import ast
import inspect
import textwrap
import numpy as np
from developsuit.controllers.local_fullband_admittance_fast import FastFullBandCore
from developsuit.controllers.local_admittance_primitives import so3_jacobian_and_rate
from developsuit.p8_a8.control import GainCore

def generalized(residual,x):
    result=np.asarray(residual).copy();result[3:]=so3_jacobian_and_rate(x[3:],np.zeros(3))[0].T@result[3:];return result

def specialized(method):
    # GainCore's function was compiled from the frozen source; inspect cannot
    # recover that synthetic code object's text reliably.
    original=GainCore.source_record['effective_source'] if method is GainCore.observe else textwrap.dedent(inspect.getsource(method))
    tree=ast.parse(original)
    class Replace(ast.NodeTransformer):
        def visit_BinOp(self,node):
            # Replace only the force in the two acceleration equations. Preserve
            # gamma/sign/gF and interpolation as spatial EEF wrench drive.
            if isinstance(node.op,ast.Div) and ast.unparse(node.right)=='p.M':
                node.left=ast.parse(ast.unparse(node.left).replace('f - p.D', 'self.stage_drive(f, xx) - p.D').replace('force - p.D','self.stage_drive(force, x) - p.D'),mode='eval').body
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if any(isinstance(t,ast.Attribute) and t.attr=='last' for t in node.targets):
                return ast.parse('self.last_raw_drive = force.copy()\nforce = generalized(force,x)').body+[node]
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Replace().visit(tree));namespace=dict(method.__globals__,generalized=generalized)
    exec(compile(tree,__file__+':power_dual','exec'),namespace)
    return namespace['observe'],dict(original=original,effective=ast.unparse(tree),
        change='only force generalized at each RK4 stage and endpoint; raw last_input remains spatial drive for original time interpolation; recorded force is generalized endpoint drive')

class InterfaceHFCore(FastFullBandCore):
    admittance_force_port='RAW_RESIDUAL'
    legacy_force_core='FAST'
    _dual_fast,source_record=specialized(FastFullBandCore.observe)
    _dual_p8,p8_source_record=specialized(GainCore.observe)
    def stage_drive(self,drive,x):
        q=generalized(drive,x);self.port_stages.append(np.array([x.copy(),drive.copy(),q.copy()]));return q
    def observe(self,tick,residual,enabled):
        legacy=GainCore.observe if self.legacy_force_core=='P8A8' else FastFullBandCore.observe
        if self.admittance_force_port=='RAW_RESIDUAL':return legacy(self,tick,residual,enabled)
        if self.admittance_force_port!='POWER_DUAL':raise ValueError('unknown force port')
        self.port_stages=[]
        return self._dual_p8(tick,residual,enabled) if self.legacy_force_core=='P8A8' else self._dual_fast(tick,residual,enabled)

def install(node,port,coordinate):
    core=node.core if hasattr(node,'core') else node.node.core
    core.legacy_force_core='P8A8' if hasattr(core,'joint_parameters') else 'FAST'
    core.__class__=InterfaceHFCore;core.admittance_force_port=port
    node.relative_coordinate_mode=coordinate
