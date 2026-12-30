import jvp as b
from pathlib import Path
def launch():
 f=b.folder
 scope=vars(b).copy();scope['folder']=f/'physical';scope['folder'].mkdir(exist_ok=True)
 code=Path('jvp.py').read_text().split('def run(arg):')[1].split('def build')[0]
 exec('def run(arg):'+code.replace('site-d.xipos[1]','site-site.mean(0)').replace('I=I,pos','I=I,site=site.copy(),pos'),scope)
 jobs=[]
 for z in f.glob('X*.npz'):
    name,key=z.stem[1:].split('_',1)
    if key.split('_')[0] not in ['zero','finite0','finite1','worst','tiny','math']:continue
    x=b.np.load(z);jobs.append((int(name),key,x['u'],x['v'],float(x['h']),False))
 b.pool(scope['run'],jobs,3)
