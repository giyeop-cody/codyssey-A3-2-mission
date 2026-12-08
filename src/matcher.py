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

def _hungarian_square(C):
    """정사각 비용 행렬의 최소 비용 완전 할당 — Hungarian(Kuhn–Munkres) 알고리즘, 퍼텐셜 방식 O(n³).

    u(행)·v(열) 퍼텐셜을 두고, 행을 하나씩 추가하며 '축소 비용 C[i,j]-u[i]-v[j]' 가 0 인 간선만으로
    증가 경로를 찾는다(최단 경로 = 다익스트라와 같은 구조). 경로를 못 찾으면 퍼텐셜을 최소 여유분 delta
    만큼 옮겨 새 0 간선을 만든다. NumPy 만 쓴다.
    """
    n = C.shape[0]
    INF = float("inf")
    u = np.zeros(n + 1); v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)      # p[j] = 열 j 에 배정된 행(1-기반, 0 = 비어 있음)
    way = np.zeros(n + 1, dtype=int)    # 증가 경로 되짚기용
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = C[i0 - 1, :] - u[i0] - v[1:]           # 행 i0 에서 각 열까지의 축소 비용
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            # 퍼텐셜 이동: 방문한 행·열은 delta 만큼, 미방문 열의 여유분은 delta 만큼 줄인다
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:                                       # 증가 경로를 따라 배정 뒤집기
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    assign = np.full(n, -1, dtype=int)
    for j in range(1, n + 1):
        if p[j]:
            assign[p[j] - 1] = j - 1
    return assign


def hungarian_manual(old, new, max_dist=50):
    """Hungarian 알고리즘 직접 구현(scipy 없이 NumPy) — 보너스 1.

    직사각 행렬은 큰 값으로 채워 정사각으로 만든 뒤 풀고, 채운 칸과 max_dist 초과 쌍은 버린다.
    2026-12-08: 이전 판은 순열 전수 탐색(n! 시간)이라 Hungarian 이 아니었고 군중에서는 쓸 수 없었다 → 교체.
    """
    if not old or not new:
        return []
    D = distance_matrix(old, new)
    r, c = D.shape
    n = max(r, c)
    pad = D.max() * 10 + 1.0
    C = np.full((n, n), pad)
    C[:r, :c] = D
    assign = _hungarian_square(C)
    return [(int(i), int(j)) for i, j in enumerate(assign[:r]) if j < c and D[i, j] <= max_dist]
