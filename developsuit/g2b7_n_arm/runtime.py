"""Original n-arm compute/apply and transaction, with only declared interfaces."""
import ast
import gzip
import inspect
import pickle
import textwrap
import types
from developsuit.g2b4_n3.runtime import Runtime as TransactionalRuntime,snapshot
from developsuit.g2b2_n3.runtime import Runtime as B2Runtime
from developsuit.g2b3_n3.physics import Runtime as B3Runtime
from .common import *
from .ports import install
from .relative import InterfaceReference,owned_message

def compile_candidate():
    original=textwrap.dedent(inspect.getsource(B2Runtime.compute));tree=ast.parse(original)
    class Interfaces(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id=='from_common':
                return ast.parse('self.ref[0].map_one(jet,i,R,desired_twist[3:],desired_acc[3:])',mode='eval').body
            if isinstance(node.func,ast.Name) and node.func.id=='certify' and ast.unparse(node.args[0])=='ref_previous':
                node.args[2]=ast.parse('self.ref1_bounds',mode='eval').body
            return self.generic_visit(node)
    tree=ast.fix_missing_locations(Interfaces().visit(tree));space=dict(B2Runtime.compute.__globals__)
    exec(compile(tree,__file__+':candidate','exec'),space)
    candidate=space['compute']
    source=textwrap.dedent(inspect.getsource(TransactionalRuntime.compute));tx=ast.parse(source)
    class Inject(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Attribute) and node.func.attr=='compute' and ast.unparse(node.func.value)=='super()':
                node.func=ast.parse('self._candidate_compute',mode='eval').body
            return self.generic_visit(node)
    tx=ast.fix_missing_locations(Inject().visit(tx));space=dict(TransactionalRuntime.compute.__globals__)
    exec(compile(tx,__file__+':transaction','exec'),space)
    return candidate,space['compute'],dict(original_candidate=original,effective_candidate=ast.unparse(tree),original_transaction=source,effective_transaction=ast.unparse(tx),
        change='only REF1 inverse coordinate interface, independent REF1 bounds and dispatch inside original transaction; Primary/Observer/RBF/apply unchanged')

class Runtime(TransactionalRuntime):
    _candidate_compute,compute,source_record=compile_candidate()
    _original_compute=types.FunctionType(B2Runtime._original_compute.__code__,dict(B2Runtime._original_compute.__globals__,owned_message=owned_message),closure=B2Runtime._original_compute.__closure__)
    def __init__(self,*args,group='S3',bound='B0',**kw):
        super().__init__(*args,governor_enabled=False,**kw)
        self.group=group;self.bound=bound;self.force_port,self.coordinate=GROUPS[group];self.ref1_bounds=output_bounds(bound)
        previous=self.ref
        self.ref=[InterfaceReference(r.grasps,r.com,copy.deepcopy(r.settings),coordinate=self.coordinate) for r in previous]
        for a,b in zip(self.ref,previous):a.round=copy.deepcopy(b.round)
        self.install_ports()
    def install_ports(self):
        for node in self.hf_nodes:install(node,self.force_port,self.coordinate)
    def inherit_n2(self,old):super().inherit_n2(old);self.install_ports()
    def authorize(self):
        require(1,2,3,4,5)
        if self.n==3:require(6,7)
        elif self.n!=2:raise RuntimeError('only n2/n3 physics authorized; general n is software qualified only')
    def diagnostics(self):
        raw=[];generalized=[];stages=[]
        for node in self.hf_nodes:
            core=node.core
            raw.append(core.last_input);generalized.append(core.last['force'])
            stages.append(np.array(getattr(core,'port_stages',np.empty((0,3,6)))))
        return dict(HF_raw_spatial_drive=np.array(raw),HF_generalized_drive=np.array(generalized),HF_power_port_stages=np.array(stages),
            receiver_reference_agreement=max(float(np.max(abs(r.last_reference-self.ref[0].last_reference))) for r in self.ref))

def n2_from_archive(path=N2_INITIAL,group='S3',phase='n2_static'):
    from developsuit.g2br0.common import fixture
    old,context,saved=fixture(path)
    m=copy.copy(old.model);d=mujoco.MjData(m);mujoco.mj_copyData(d,m,old.data)
    rt=Runtime(m,d,N2_XML,copy.deepcopy(old.calibration),tick=old.offset,previous=old.previous,
        primary_config=old.controller,transition_enabled=False,group=group)
    rt.inherit_n2(old);rt.phase=phase
    if saved.get('relative') is not None and saved['relative'].get('ref') is not None:
        previous_tick=old.offset-1;relative=saved['relative'];age=(previous_tick-relative['epoch'])*DT;r=relative['ref']
        last=np.array([r[0]+age*r[1]+.5*age**2*r[2],r[1]+age*r[2],r[2]])
        from developsuit.runtime.local_fullband_plant import quat2mat
        R=quat2mat(old.schedule['desired_pose'][8500+previous_tick,3:])
        legacy=InterfaceReference(rt.calibration['grasps'],rt.calibration['com'],rt.ref[0].settings)
        rt.last_reference_jet=legacy.map_local(last[:,None,:],R,old.schedule['desired_twist'][8500+previous_tick,3:],old.schedule['desired_acceleration'][8500+previous_tick,3:])
    if saved.get('relative') is not None and old.offset%10:
        raise RuntimeError('non-epoch old n2 cache conversion requires exact per-sender packet jets; do not invent a modal-only chart conversion')
    return rt,old.schedule,context

def n3_from_archive(group='S3',bound='B0'):
    with gzip.open(B3/'T1_FULL_CONTROL/INITIAL.pkl.gz','rb') as stream:saved=pickle.load(stream)
    original=saved['data'];m=original.model;d=mujoco.MjData(m);mujoco.mj_copyData(d,m,original)
    rt=Runtime(m,d,N3_XML,saved['calibration'],transition_enabled=True,group=group,bound=bound,tick=saved['state']['tick'],previous=saved['state']['previous'])
    for key,value in saved['state'].items():
        if key not in ('ref',):setattr(rt,key,copy.deepcopy(value))
    for new,old in zip(rt.ref,saved['state']['ref']):new.round=copy.deepcopy(old.round)
    # Last committed reference is a physical local x/v/a; retained for a
    # continuous switch. Packet epoch is refreshed before the next sample.
    rt.install_ports();rt.acquisition=copy.deepcopy(saved['acquisition']);rt.observer.estimate_count=saved['observer_count'];rt.phase='n3_static'
    return rt
