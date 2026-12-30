import os,sys
from pathlib import Path
scheme,tag=sys.argv[1:];os.environ['SCHEME7']=scheme
R7=Path(os.environ['R7']);H7=Path(os.environ['H7'])
if scheme!='OFF':assert (H7/'prediction_frozen.json').exists()
if tag.startswith('G'):
 import adapter
 from dynamic7 import Dynamic
 adapter.Feedback=Dynamic
 code=(Path(os.environ['H6'])/'worker6.py').read_text().split("if __name__")[0]
 code=code.replace("p=path6(c,g,b)","p=R7/g/(c+'_'+b)").replace("row.update(q=q","row.update(r.fb.record)\n    row.update(q=q").replace("sha(H6/'worker6.py')","sha(H7/'worker7.py')")
 (R7/scheme).mkdir(exist_ok=True)
 exec(code)
 run(tag[:2],scheme,tag[3:])
else:
 os.environ['R5']=str(R7);sys.argv=['worker5.py','F11',tag]
 code=(Path(os.environ['H5'])/'worker5.py').read_text().replace('dst5=root5/label5','dst5=root5/scheme').replace('stats5=[];',"""code5=code5.replace('from gain import Feedback','from dynamic7 import Dynamic as Feedback')
stats5=[];""")
 exec(code)
