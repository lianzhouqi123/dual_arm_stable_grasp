import os,sys
from pathlib import Path
from cases import *
job4=sys.argv[1];tag4,lam4=cases[job4];base4=job4.startswith('B')
os.environ.update(TAGH=job4,SCHEME7='P0')
import port
from port import RR
folder4=RR/'raw'/job4
assert not folder4.exists()
folder4.mkdir()
if tag4.startswith('G'):
 import adapter
 if not base4:adapter.Feedback=port.Port
 code=(Path(os.environ['H6'])/'worker6.py').read_text().split("if __name__")[0]
 code=code.replace("p=path6(c,g,b)","p=folder4/'G4_11'").replace("if b=='00':ref*=0","ref*=lam4*scale4/old4").replace('    a=r.compute','    port.capture(r,j,r.fb,t,ref)\n    a=r.compute')
 if not base4:code=code.replace("row.update(q=q","row.update(r.fb.record)\n    row.update(q=q")
 exec(code)
 run('G4','B3' if base4 else 'P0','11')
else:
 os.environ['R5']=str(folder4);sys.argv=['worker5.py','B3' if base4 else 'F11',tag4]
 def patch(code):
    code=code.replace('from gain import Feedback','from port import Port as Feedback').replace('    row = sample(r, w)','    port.capture(r,j,controller)\n    row = sample(r, w)')
    if lam4>0:code=code.replace('mount = mount_schedule(z, plan_from_config(cfg))','mount = mount_schedule(z, plan_from_config(cfg))\noriginal4=mount.copy()\nmount*=lam4*scale4/old4').replace('== full','== digest(original4)')
    return code
 code=(Path(os.environ['H5'])/'worker5.py').read_text().replace('stats5=[];', 'code5=patch(code5)\nstats5=[];')
 exec(code)
(RR/(job4+'.ok')).touch()
if job4 in live:
    import branches
    branches.launch()
    if os.environ.get('FULL') == '1':
        import jvp, extra, refine
        jvp.launch()
        extra.launch()
        refine.launch()
        if job4 == 'P1':
            import direct
            direct.hist(['P1'])
            direct.calculate()
            import lift, worst, joint_test, finepulse
            lift.calc('P1',12000)
            worst.launch()
            joint_test.launch()
            finepulse.launch()
        import center
        center.launch()
