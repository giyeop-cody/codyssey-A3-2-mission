"""Matching strategies; Hungarian is optional and falls back to greedy."""
import numpy as np

def center(b): return np.array(((b[0]+b[2])/2,(b[1]+b[3])/2),float)
def distance_matrix(old,new): return np.array([[np.linalg.norm(center(a)-center(b)) for b in new] for a in old])
def greedy(old,new,max_dist=50):
    D=distance_matrix(old,new); pairs=[]
    for flat in np.argsort(D,axis=None):
        i,j=np.unravel_index(flat,D.shape)
        if D[i,j]>max_dist or any(x==i for x,_ in pairs) or any(y==j for _,y in pairs): continue
        pairs.append((i,j))
    return pairs
def hungarian(old,new,max_dist=50):
    if not old or not new:return []
    try:
        from scipy.optimize import linear_sum_assignment
        r,c=linear_sum_assignment(distance_matrix(old,new)); return [(int(i),int(j)) for i,j in zip(r,c) if distance_matrix(old,new)[i,j]<=max_dist]
    except ImportError: return greedy(old,new,max_dist)
