import os,sys
from pathlib import Path
tag=sys.argv[1];os.environ.update(TAGH=tag,SCHEME7='P0')
import port
from port import capture,RR
scheme='replay'
if tag.startswith('G'):
 import adapter
 adapter.Feedback=port.Port
 code=(Path(os.environ['H6'])/'worker6.py').read_text().split("if __name__")[0]
 code=code.replace("p=path6(c,g,b)","p=RR/g/(c+'_'+b)").replace("row.update(q=q","row.update(r.fb.record)\n    row.update(q=q").replace('    a=r.compute','    port.capture(r,j,r.fb,t,ref)\n    a=r.compute')
 exec(code)
 run(tag[:2],scheme,tag[3:])
else:
 os.environ['R5']=str(RR);sys.argv=['worker5.py','F11',tag]
 def patch(code):
    return code.replace('from gain import Feedback','from port import Port as Feedback,capture').replace('    row = sample(r, w)','    capture(r,j,controller)\n    row = sample(r, w)')
 code=(Path(os.environ['H5'])/'worker5.py').read_text().replace('dst5=root5/label5','dst5=root5/scheme').replace('stats5=[];',"""code5=patch(code5)
stats5=[];""")
 exec(code)
from common7 import qualify
qualify(port.tag,port.RR)
import trials
from parallel import isolated
def run_trial(job):
    trials.run(*job)
jobs = [(j,b,h*t) for j in (100,12000) for b,L in [('mode',[.001,.01,.1]),('base',[.01,.1]),('ref',[.1])] for h in L for t in [-1,1]]
isolated(run_trial,[(100,'zero',0),(12000,'zero',0)]+jobs)
