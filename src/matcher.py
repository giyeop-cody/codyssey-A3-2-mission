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
  # 직접 구현(assign_min_cost)과 같은 문제(게이트 + '짝 없음' 비용)를 scipy 로 푼다 — 대조용
  return assign_min_cost(distance_matrix(old,new),max_dist,solver=lambda S:linear_sum_assignment(S)[1])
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


def _components(ok):
    """게이트를 통과한 칸(ok)으로 이어진 행·열 묶음 — 서로 영향을 주지 않는 묶음은 따로 풀어도 답이 같다."""
    r, c = ok.shape
    parent = list(range(r + c))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(*np.nonzero(ok)):
        parent[find(int(i))] = find(r + int(j))
    groups = {}
    for i in range(r):
        if ok[i].any():
            groups.setdefault(find(i), ([], []))[0].append(i)
    for j in range(c):
        if ok[:, j].any():
            groups.setdefault(find(r + j), ([], []))[1].append(j)
    return list(groups.values())


def assign_min_cost(C, max_cost, unmatched_cost=None, solver=None):
    """비용 행렬 C(직사각 가능)에서 총비용이 최소인 일대일 배정을 직접 구현 Hungarian 으로 구한다.

    - 게이트: max_cost 를 넘는 칸은 '짝지을 수 없음'이다.
    - '짝 없음' 비용(unmatched_cost, 기본 max_cost/2): 행·열마다 짝 없이 남는 선택지를 두고 그 비용을 매긴다.
      이게 없으면 Hungarian 은 게이트 안에서 **짝의 개수부터 최대로** 만들어, 가까운 짝 하나 대신 먼 짝 둘을
      고른다(실제 영상 18개에서 ID Switch 를 늘린 원인, 2026-12-08). 짝 하나(비용 d)는 둘 다 비워 두는 비용
      2·unmatched_cost 보다 쌀 때만 맺어진다.
    - 확장 행렬: [[C, 행별 짝없음 대각], [열별 짝없음 대각, 0]] — 크기 (r+c). 게이트로 이어진 묶음별로 따로 푼다.
    """
    C = np.asarray(C, float)
    if C.size == 0:
        return []
    ok = C <= max_cost
    if not ok.any():
        return []
    u = max_cost / 2 if unmatched_cost is None else unmatched_cost
    pairs = []
    for rows, cols in _components(ok):
        sub, sok = C[np.ix_(rows, cols)], ok[np.ix_(rows, cols)]
        r, c = sub.shape
        big = (float(sub[sok].max()) + 2 * u + 1.0) * (r + c + 1)   # 어떤 정상 배정 합보다도 큰 값
        S = np.full((r + c, r + c), big)
        S[:r, :c] = np.where(sok, sub, big)
        S[np.arange(r), c + np.arange(r)] = u          # 행 i 가 짝 없이 남음
        S[r + np.arange(c), np.arange(c)] = u          # 열 j 가 짝 없이 남음
        S[r:, c:] = 0.0                                # 짝 없음끼리
        assign = (solver or _hungarian_square)(S)
        pairs += [(rows[i], cols[j]) for i, j in enumerate(assign[:r]) if j < c and sok[i, j]]
    return sorted((int(i), int(j)) for i, j in pairs)


def hungarian_manual(old, new, max_dist=50):
    """Hungarian 알고리즘 직접 구현(scipy 없이 NumPy) — 보너스 1. 앱·배치의 기본 매칭.

    중심 거리 행렬에서 max_dist(50px) 를 넘는 쌍은 게이트로 막고, '짝 없음'에 25px(=max_dist/2) 비용을 준 뒤
    총비용이 최소인 배정을 고른다(assign_min_cost).
    2026-12-08: 이전 판은 순열 전수 탐색(n! 시간)이라 Hungarian 이 아니었고 군중에서는 쓸 수 없었다 → 교체.
    """
    if not old or not new:
        return []
    return assign_min_cost(distance_matrix(old, new), max_dist)
