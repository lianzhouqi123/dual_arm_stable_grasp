from combine import *
src=Path('combine.py').read_text().split("if __name__")[0].replace("RR/'steps'/f'{tag}_{j+k}.npz'","(RR/'fine'/f'{tag}_{j+k}.npz' if (RR/'fine'/f'{tag}_{j+k}.npz').exists() else RR/'steps'/f'{tag}_{j+k}.npz')").replace("RR/(name+'.npz')","RR/('refined_'+name+'.npz')")
exec(src)
