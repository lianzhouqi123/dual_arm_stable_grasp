import os,sys
from pathlib import Path
level,scheme,tag=sys.argv[1:];os.environ['SCHEME7']='P0'
os.environ['R5']=str(Path(os.environ['RR'])/level);sys.argv=['worker5.py','B3' if scheme=='B3' else 'F11','D1'+tag]
def intervene(code):
 assert code.count('[0.5, 0.5]')==1
 return code.replace('[0.5, 0.5]',str([int(level)/100]*2)).replace('from gain import Feedback','from dynamic7 import Dynamic as Feedback')
code=(Path(os.environ['H5'])/'worker5.py').read_text().replace('dst5=root5/label5','dst5=root5/scheme').replace('stats5=[];','code5=intervene(code5)\nstats5=[];')
exec(code)
