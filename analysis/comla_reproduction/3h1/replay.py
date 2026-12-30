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
import probe
from parallel import isolated
jobs = sorted(port.snap) if os.environ['FULL']=='1' else [100,12000]
isolated(probe.one, jobs)
isolated(probe.refine, jobs)
if os.environ['FULL']=='1':
    if port.tag=='11':
        isolated(probe.witness,[490,3000,14420,16490])
        isolated(probe.modes,[100,3000,8490,8500,12000,14420,15510])
    elif port.tag!='00':
        isolated(probe.modes,[12000])
