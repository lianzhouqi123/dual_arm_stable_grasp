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
from parallel import isolated
import ticks, fine, combine, refinement, ordered_test
import json
from collections import defaultdict
blocks = [name for name in json.load(open('configuration.json'))['jobs']
          if name.rsplit('_',1)[0] == port.tag]
tables = defaultdict(list)
for block in blocks:
    j = int(block.rsplit('_',1)[1])
    isolated(ticks.do,range(j,j+11))
    if j in (100,8500):
        isolated(fine.do,range(j,j+(11 if j==100 else 2)))
    for k,rows in combine.run(block).items():
        tables[k].extend(rows)
    if j in (100,8500):
        for k,rows in refinement.run(block).items():
            tables['fine_'+k].extend(rows)
    ordered_test.test30(j)
for name,rows in tables.items():
    combine.write(name+'_'+port.tag,rows)
