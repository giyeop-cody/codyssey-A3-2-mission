"""Deterministic matching strategies for detection association."""
import numpy as np

def center(b): return np.array(((b[0]+b[2])/2,(b[1]+b[3])/2),float)
def distance_matrix(old,new): return np.array([[np.linalg.norm(center(a)-center(b)) for b in new] for a in old])
def greedy(old,new,max_dist=50):
 if not old or not new:return []
 D=distance_matrix(old,new); pairs=[]
 for flat in np.argsort(D,axis=None):
  i,j=np.unravel_index(flat,D.shape)
  if D[i,j]>max_dist or i in [x for x,_ in pairs] or j in [y for _,y in pairs]:continue
  pairs.append((int(i),int(j)))
 return pairs
def hungarian(old,new,max_dist=50):
 if not old or not new:return []
 try:
  from scipy.optimize import linear_sum_assignment
  D=distance_matrix(old,new); r,c=linear_sum_assignment(D)
  return [(int(i),int(j)) for i,j in zip(r,c) if D[i,j]<=max_dist]
 except ImportError:return greedy(old,new,max_dist)
def iou(a,b):
 x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1)
 aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]); return inter/max(aa+bb-inter,1e-9)
def iou_match(old,new,min_iou=.1):
 candidates=sorted(((iou(a,b),i,j) for i,a in enumerate(old) for j,b in enumerate(new)),reverse=True); out=[]
 for score,i,j in candidates:
  if score<min_iou or i in [x for x,_ in out] or j in [y for _,y in out]:continue
  out.append((i,j))
 return out

def hungarian_manual(old,new,max_dist=50):
    """Exact assignment for small educational batches without scipy."""
    import itertools
    if not old or not new:return []
    D=distance_matrix(old,new); best=None
    for cols in itertools.permutations(range(len(new)), min(len(old),len(new))):
        n=min(len(old),len(new)); cost=sum(D[i,cols[i]] for i in range(n))
        if best is None or cost<best[0]: best=(cost,cols)
    return [(i,int(j)) for i,j in enumerate(best[1]) if D[i,j]<=max_dist]
