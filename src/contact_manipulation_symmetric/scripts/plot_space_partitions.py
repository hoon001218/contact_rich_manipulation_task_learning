"""Matched views for compare_space_partitions. All physical coordinates are in 5 mm cells."""
import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Polygon
import numpy as np

INK = '#153148'
SLATE = '#52677b'
TEAL = '#73d1c0'
GREEN = '#136858'
OTHER = '#c0d4e4'
LIGHT = '#e3f3f2'
BG = '#f3f5f8'
YELLOW = '#ffc457'
BROWN = '#674114'
RED = '#b33041'
PURPLE = '#8f73c3'

NAMES = {
    'cup_1': '컵', 'cup_2': '컵', 'mug_1': '머그', 'mug_2': '머그', 'bottle_1': '병', 'can_1': '캔',
    'ycb_003_cracker_box': '크래커 상자', 'ycb_004_sugar_box': '설탕 상자',
    'ycb_005_tomato_soup_can': '수프 캔', 'ycb_006_mustard_bottle': '머스터드 용기',
}
OUTCOME = {
    'both': '두 방식 모두 표현', 'area_only': '면적 우선만 표현', 'short_only': '짧은 변 우선만 표현',
    'vision_miss': '검출 범위 부족', 'edge_miss': '격자 경계 오차', 'axis_miss': '축 정렬 한계',
    'split_miss': '두 분할 모두 누락',
}
# The first pages include gains, losses and controls. The catalogue contains every tested side once.
FEATURED = [
    (7078, 'dense_0021', 'right'), (7078, 'sparse_0011', 'left'),
    (7078, 'sparse_0001', 'right'), (7078, 'dense_0020', 'left'),
    (7078, 'dense_0024', 'right'), (7078, 'sparse_0012', 'left'),
    (42, 'sparse_0000', 'left'), (7078, 'dense_0005', 'left'),
    (42, 'dense_0007', 'right'), (42, 'sparse_0010', 'right'),
    (42, 'dense_0000', 'left'), (42, 'sparse_0005', 'left'),
    (7078, 'dense_0023', 'right'), (42, 'sparse_0014', 'right'),
    (7078, 'dense_0018', 'right'), (42, 'dense_0014', 'right'),
]


def viewport(case):
    """Same zoom for both methods. Clamp to the 182 × 80 shelf."""
    p = case['box']
    h = max(25, 1.38*np.ptp(p[:, 1]), np.ptp(p[:, 0])*.83)
    size = np.array([1.76*h, h])
    lo = np.clip(p.mean(0)-size/2, 0, [182, 80]-size)
    return np.r_[lo, lo+size]


def setup(ax, view):
    x, y, r, b = view
    ax.set(xlim=(x,r), ylim=(b,y), aspect='equal', xticks=[], yticks=[], facecolor=BG)
    for spine in ax.spines.values():
        spine.set_color('#d5dfe7')
        spine.set_linewidth(.6)


def initial(ax, case):
    setup(ax, (0, 0, 182, 80))
    x, r = case['access']
    ax.axvspan(x, r, color='#e7dfef', alpha=.68)
    for i, obj in enumerate(case['objects']):
        ax.add_patch(Polygon(obj, facecolor=PURPLE if i == 0 else '#b3c3d0', edgecolor='white', lw=.8))
    src, dst = case['start'], case['box']
    ax.add_patch(Polygon(src, facecolor='#fff0cf', edgecolor=BROWN, lw=1.1, ls='--'))
    a, b = src.mean(0)
    c, d = dst.mean(0)
    ax.plot([a, a, c], [b, d, d], color=BROWN, ls=(0,(3,2)), lw=1.15, zorder=2)
    draw_box(ax, dst, .95)


def draw_box(ax, p, width):
    ax.add_patch(Polygon(p, facecolor=YELLOW, alpha=.78, edgecolor='none', zorder=3))
    ax.add_patch(Polygon(p, facecolor='none', edgecolor=BROWN, lw=width, zorder=4))
    ax.plot(*p.mean(0), marker='o', color=INK, ms=2.35*width, zorder=6)


def panel(ax, case, i):
    view = viewport(case)
    setup(ax, view)
    p = case['box']
    cx, cy = p.mean(0)
    x, y, r, f = view
    # The pale background preserves visible slivers removed by the area filter.
    ax.imshow(case['free'], cmap=mpl.colors.ListedColormap([BG, LIGHT]), extent=(0,182,80,0),
              interpolation='nearest', origin='upper', vmin=0, vmax=1)
    selected = None
    for a, b, c, d in case['tiles'][i]:
        if a >= r or c <= x or b >= f or d <= y:
            continue
        focus = a <= cx < c and b <= cy < d
        if focus:
            selected = a,b,c,d
        ax.add_patch(Rectangle((a,b), c-a, d-b, facecolor=TEAL if focus else OTHER,
                               edgecolor='white', lw=1.1))
    draw_box(ax, p, 1.35)
    ok = case['row'][('shown_area','shown_short')[i]]
    if selected is None:
        assert not ok
        return '중심 조각 제외'
    a,b,c,d = selected
    assert bool(ok) == bool((p.min(0)>=[a-1e-6,b-1e-6]).all() and (p.max(0)<=[c+1e-6,d+1e-6]).all())
    if not ok:
        line = dict(color=RED, lw=1.55, ls=(0,(3,1.6)), zorder=5)
        for u in (a, c):
            if p[:, 0].min()<u<p[:, 0].max():
                ax.plot([u,u], [b,d], **line)
        for v in (b, d):
            if p[:, 1].min()<v<p[:, 1].max():
                ax.plot([a,c], [v,v], **line)
    return f'{5*(c-a)} × {5*(d-b)} mm'


def caption(r):
    direction = '왼쪽' if r['side']=='left' else '오른쪽'
    route = '전방 경유' if r['kind']=='front' else '직행 가능'
    return f"{NAMES.get(r['blocker'], r['blocker'])}   ·   {direction}   ·   {route}"


def sheet(cases, page):
    fig = Figure(figsize=(12.6, 12.6))
    def text(x, y, s, size=11, color=INK, ha='left', weight='normal'):
        fig.text(x, y, s, size=size, color=color, ha=ha, va='center', weight=weight)
    title = '오른쪽 경로만 있는 배치에서의 분할 결과' if page == 4 else '같은 도착 위치에서 본 직사각형 분할'
    text(.03, .966, title, 19, weight='bold')
    text(.97, .968, f"한 조각에 들어간 후보  /  초기 마스크 내 후보     ·     {page:02d}", 11, SLATE, 'right')
    xs = (.03, .357, .675)
    widths = (.301, .296, .296)
    for x, w, title in zip(xs, widths, ('초기 배치  ·  평가용 OBB','면적 우선','짧은 변 우선')):
        text(x+w/2, .918, title, 14, INK, 'center', 'bold')
    for i, case in enumerate(cases):
        r = case['row']
        y = .891 - .209*i
        fig.add_artist(Line2D([.028,.972],[y,y], transform=fig.transFigure, color='#d3dfe7', lw=.8))
        y -= .021
        text(xs[0], y, caption(r), 11.6, weight='bold')
        setup_y = y-.171
        initial(fig.add_axes([xs[0],setup_y+.002,widths[0],.157]), case)
        tag = f"{r['seed']}   /   {r['scene'][-4:]}    ·    물체 {r['objects']}개"
        text(xs[0], y-.18, tag, 10, SLATE)
        text(xs[0]+widths[0], y-.18, OUTCOME[r['case']], 10, INK, 'right')
        for j, m in enumerate(['area','short_side']):
            x, w = xs[j+1], widths[j+1]
            dim = panel(fig.add_axes([x,setup_y-.004,w,.166]), case,j)
            text(x,y,dim,10.5,SLATE)
            total = f"{r[m]:,} / {r['mask']:,}" if r['mask'] else '마스크 내 후보 없음'
            text(x+w,y,total,12, GREEN if r[m] else RED,'right','bold')
    handles = [Patch(facecolor=PURPLE,label='Target'),Patch(facecolor=YELLOW,edgecolor=BROWN,label='Blocker 도착 OBB'),
               Patch(facecolor=TEAL,label='중심이 속한 조각'),Patch(facecolor=OTHER,label='다른 조각'),
               Line2D([0],[0],color=RED,ls='--',label='OBB를 가로지르는 분할선')]
    fig.legend(handles=handles,loc='lower center',ncol=5,bbox_to_anchor=(.5,.012),frameon=False,fontsize=10.5,
               labelcolor=SLATE, handlelength=1.5, columnspacing=1.9)
    return fig


def positions_figure(cases):
    fig = Figure(figsize=(12, 7.35))
    fig.text(.03,.942,'분할 후 한 조각에 들어가는 Blocker 중심 위치',size=18,weight='bold')
    fig.text(.97,.944,'시드 7078   ·   5 mm 간격',ha='right',size=11,color=SLATE)
    for i,case in enumerate(cases):
        y=.807-.397*i
        r=case['row']
        fig.text(.03,y+.055,caption(r)+f"     /     {r['scene'][-4:]}    물체 {r['objects']}개",size=13,weight='bold')
        for j,method in enumerate(('면적 우선','짧은 변 우선')):
            x=.03+.487*j
            fig.text(x,y,method,size=12,color=SLATE)
            count = int(case['hits'][j].sum())
            fig.text(x+.45,y,f"{count:,} / {r['mask']:,}개",size=13,ha='right',weight='bold',color=GREEN)
            ax=fig.add_axes([x,y-.315,.45,.304])
            setup(ax,(0,0,182,80))
            for a,b,c,d in case['tiles'][j]:
                ax.add_patch(Rectangle((a,b),c-a,d-b,fc='#dae5ee',ec='white',lw=1))
            ax.add_patch(Polygon(case['start'],fc='#fff0cf',ec=BROWN,lw=1,ls='--'))
            for keep,color,s in ((case['visible'], '#aa8b82', 4), (case['hits'][j], '#117667',5)):
                ax.scatter(*case['positions'][keep].T, s=s, marker='s', c=color, linewidths=0, zorder=5)
    handles = [Patch(fc='#fff0cf',ec=BROWN,ls='--',label='Blocker 시작 위치'),
               Patch(fc='#dae5ee',label='분할 조각'), Patch(fc='#117667',label='한 조각에 포함'),
               Patch(fc='#aa8b82',label='한 조각에 미포함')]
    fig.legend(handles=handles,loc='lower center',ncol=4,bbox_to_anchor=(.5,.006),frameon=False,fontsize=11,
               labelcolor=SLATE, handlelength=1.5, columnspacing=2)
    return fig


def ordered_cases(cases):
    items = {(c['row']['seed'],c['row']['scene'],c['row']['side']):c for c in cases}
    order = [items[k] for k in FEATURED] + [items[k] for k in sorted(set(items)-set(FEATURED))]
    assert len(order)==len(cases)
    return order


def render(cases, out):
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['NanumBarunGothic','Noto Sans CJK KR','DejaVu Sans'],
                         'pdf.fonttype':42,'axes.unicode_minus':False})
    order = ordered_cases(cases)
    positions_figure(order[4:6]).savefig(out/'centers.png',dpi=190)
    with PdfPages(out/'cases.pdf',metadata={'Title':'초기 관측 빈 공간의 분할 비교'}) as pdf:
        for first in range(0,len(order),4):
            page = first//4+1
            group = order[first:first+4]
            fig = sheet(group,page)
            if page<=4:
                fig.savefig(out/f'cases_{page:02d}.png',dpi=180)
            pdf.savefig(fig,dpi=100)
            fig.clear()
