"""README 그림 생성 (OpenCV 4.x 필요 — HOG 사용).

  figures/gallery_before_after.jpg  같은 프레임에서 과제 원형 vs 개선판(HOG+배경차분 + 지문 확인 멈춤 유지)
  figures/methods_by_group.png      묶음별 놓친 비율 · 엉뚱한 곳 박스 (reports/rules/results.json)
  figures/matching_bonus.png        매칭 전략별 ID Switch · 추적 유지율 (reports/metrics.json)
"""
import importlib.util, json, sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / 'figures'
for f in font_manager.findSystemFonts():
    if 'wqy-zenhei' in f or 'Nanum' in f or 'NotoSansCJK' in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False

# 검증된 기본 팔레트 1~3번(청·주황·청록) — 세 계열까지는 색각 이상에서도 구분됨
C = ['#257de0', '#f47230', '#00b894']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def style(ax):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped_hbar(ax, groups, series, labels, title, xmax):
    style(ax)
    n = len(series)
    h = 0.8 / n
    y = np.arange(len(groups))
    for k, (vals, lab) in enumerate(zip(series, labels)):
        yy = y - 0.4 + h * (k + 0.5)
        ax.barh(yy, vals, height=h - 0.04, color=C[k], label=lab, edgecolor='white', linewidth=1.5)
        for v, yv in zip(vals, yy):
            ax.text(v + xmax * 0.01, yv, f'{v:.1f}%', va='center', fontsize=8.5, color=INK)
    ax.set_yticks(y, groups, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc='left', fontsize=11, color=INK)


def methods_chart():
    d = json.loads((ROOT / 'reports/rules/results.json').read_text())
    combos = [('A', '과제 원형 (MOG2 · 위치만)'), ('C', 'HOG + 배경 차분'), ('C3', 'HOG + 배경 차분 + 멈춤 유지')]

    def grp(r):
        if r['camera'] == 'moving':
            return '카메라 이동 (7)'
        return '고정 · 10명 이하 (4)' if r['mean_people_per_frame'] <= 10 else '고정 · 10명 초과 (7)'
    groups = ['고정 · 10명 이하 (4)', '고정 · 10명 초과 (7)', '카메라 이동 (7)', '전체 18개']
    miss, false = [], []
    for c, _ in combos:
        m, f = [], []
        for g in groups:
            vs = [r for r in d['videos'] if g == '전체 18개' or grp(r) == g]
            x = [r['results'][c] for r in vs]
            m.append(100 * sum(a['missed'] for a in x) / sum(a['eligible'] for a in x))
            f.append(100 * sum(a['n_false'] for a in x) / sum(a['n_box'] for a in x))
        miss.append(m); false.append(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    grouped_hbar(axes[0], groups, miss, [l for _, l in combos], '놓친 비율 (낮을수록 좋음)', 100)
    grouped_hbar(axes[1], groups, false, [l for _, l in combos], '엉뚱한 곳 박스 (낮을수록 좋음)', 100)
    axes[1].set_yticks([])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle('같은 18개 공개 영상 · 같은 채점 규칙 — 검출·추적 방식만 바꿨을 때', x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(FIG / 'methods_by_group.png', facecolor='white')


def matching_chart():
    m = json.loads((ROOT / 'reports/metrics.json').read_text())
    names = {'greedy': 'greedy (원형)', 'hungarian': 'Hungarian (scipy)', 'hungarian_manual': 'Hungarian (직접, 기본)',
             'iou': 'IoU', 'kalman': '칼만', 'kalman_hungarian': '칼만+Hungarian'}
    keys = list(names)
    sw = [m['matching'][k] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    for ax, vals, title, xmax, fmt in (
            (axes[0], sw, 'ID Switch 합 (낮을수록 좋음)', max(sw) * 1.15, '{:.0f}'),
            (axes[1], [m['matching_retention_pct'][k] for k in keys], '추적 유지율 (높을수록 좋음)', 100, '{:.1f}%')):
        style(ax)
        y = np.arange(len(keys))
        ax.barh(y, vals, height=0.6, color=C[0])
        for v, yy in zip(vals, y):
            ax.text(v + xmax * 0.01, yy, fmt.format(v), va='center', fontsize=9, color=INK)
        ax.set_yticks(y, [names[k] for k in keys], color=INK)
        ax.invert_yaxis(); ax.set_xlim(0, xmax)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
    axes[1].set_yticks([])
    fig.suptitle('짝짓기 비교 — MOT17-02·04·09 각 20초, 같은 검출(MOG2)', x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / 'matching_bonus.png', facecolor='white')


def gallery(frame_no=300):
    from src.bgsubtract import create_mog2
    from src.detector import clean_mask, to_bboxes
    from src.tracker import Tracker
    from src.appearance import FingerprintTracker
    from src.people import HybridDetector
    spec = importlib.util.spec_from_file_location('eb', ROOT / 'scripts/evaluate_benchmark.py')
    eb = importlib.util.module_from_spec(spec); spec.loader.exec_module(eb)
    vids = [('09', '고정 · 상점가 (10명)'), ('04', '고정 · 야간 군중 (45명)'), ('11', '카메라 이동 · 쇼핑몰')]
    rows = {'A': [], 'C3': []}
    for seq, label in vids:
        paths, gt, fps, (W, H), _ = eb.load_mot17(seq)
        s = 960 / W
        mog, tr_a = create_mog2(detect_shadows=False), Tracker()
        hyb = HybridDetector()
        tr_c = FingerprintTracker(hold=True, w_app=0.0, app_gate=1.0, reid_gate=1.0, reid_dist=50)
        for p in paths[:frame_no]:
            im = cv2.resize(cv2.imread(str(p)), (960, round(H * s)))
            ta = tr_a.update(to_bboxes(clean_mask(mog.apply(im))))
            tc = tr_c.update([(*b, 1.0) for b in hyb(im)], im)
        g = gt[gt[:, 0] == frame_no]
        for key, ts in (('A', ta), ('C3', tc)):
            out = im.copy()
            for _, _, x, y, w, h, v in g:  # 정답: 얇은 흰 선
                if v > 0.5:
                    cv2.rectangle(out, (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s)), (255, 255, 255), 1)
            for t in ts:
                if t.missed:
                    continue
                x1, y1, x2, y2 = (int(v) for v in t.bbox)
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
            rows[key].append((cv2.cvtColor(out, cv2.COLOR_BGR2RGB), label, sum(1 for t in ts if not t.missed)))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), dpi=110)
    for r, (key, title) in enumerate((('A', '과제 원형: MOG2 + 위치 추적'), ('C3', '개선판: HOG + 배경 차분 + 멈춤 유지'))):
        for c, (img, label, nbox) in enumerate(rows[key]):
            ax = axes[r, c]
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            ax.set_title(f'{title}\n{label} · 박스 {nbox}개', fontsize=10, loc='left', color=INK)
    fig.suptitle(f'MOT17 프레임 {frame_no} — 흰 선 = 정답 사람, 초록 = 프로그램이 찾은 박스', x=0.01, ha='left', fontsize=12, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.04, hspace=0.32)
    fig.savefig(FIG / 'gallery_before_after.jpg', facecolor='white', pil_kwargs={'quality': 85})


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    only = sys.argv[1:] or ['methods', 'matching', 'gallery']
    if 'methods' in only: methods_chart()
    if 'matching' in only: matching_chart()
    if 'gallery' in only: gallery()
    print('ok')
