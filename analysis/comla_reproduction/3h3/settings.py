import numpy as np,json
arms=json.load(open('frozen.json'))['rbf']['arms']
phi,kb,kv=[np.concatenate([a[k] for a in arms]) for k in ('boundary_layer','kb','ks')]
radii=np.array([[a['projection_radius'][k] for k in 'MCBG'] for a in arms])
