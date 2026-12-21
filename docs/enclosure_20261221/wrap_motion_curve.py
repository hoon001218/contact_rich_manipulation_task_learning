"""Compare candidate displacement costs on the same recorded B-gate intervals."""
from itertools import chain

import numpy as np

from wrap_motion_cost import OUT, ROOT, SECOND, REVIEW, replay, write

CAP = .09
CURVES = {
    'linear15': (15., None),
    'square15_40': (15., 40.),
    'square10_50': (10., 50.),
    'square10_40': (10., 40.),
}


def cost(peak_mm, tolerance, scale):
    excess = np.maximum(np.asarray(peak_mm) - tolerance, 0.)
    return .001 * excess if scale is None else .03 * (excess / scale)**2


def increments(peak_mm, tolerance, scale):
    # A valid B interval resets the peak to zero. Never refund an earlier cost.
    target = cost(peak_mm, tolerance, scale)
    increase = np.diff(target, prepend=0.).clip(min=0.)
    return np.diff(np.minimum(np.cumsum(increase), CAP), prepend=0.)


def compare():
    data = chain(replay(ROOT, ROOT, include_trace=True), replay(SECOND, REVIEW, include_trace=True))
    for row in data:
        peak, gate, first = row['trace']
        result = {k: row[k] for k in ('model', 'recording', 'scene', 'asset', 'scope', 'ever_qualified',
                                       'pre_peak_mm', 'post_peak_mm', 'pre_hold', 'total_hold')}
        for name, params in CURVES.items():
            delta = increments(peak, *params)
            assert np.all(delta[gate] == 0.) and np.all(delta >= 0.) and delta.sum() <= CAP + 1.e-10
            result[name + '_pre'] = delta[:first].sum()
            result[name + '_total'] = delta.sum()
        assert np.isclose(result['linear15_total'], -row['total_cost_15'])
        assert np.isclose(result['linear15_pre'], -row['pre_cost_15'])
        yield result


def aggregate(rows):
    for model, scope in sorted({(r['model'], r['scope']) for r in rows}):
        for flag in (1, 0):
            group = [r for r in rows if (r['model'], r['scope'], r['ever_qualified']) == (model, scope, flag)]
            for name in CURVES:
                pre = np.array([r[name+'_pre'] for r in group])
                total = np.array([r[name+'_total'] for r in group])
                yield dict(model=model, scope=scope, ever_qualified=flag, scenes=len(group), curve=name,
                           mean_pre=pre.mean(), mean_total=total.mean(), median_total=np.median(total),
                           p90_total=np.quantile(total, .90), capped=int((total >= CAP - 1.e-10).sum()),
                           mean_hold=np.mean([r['total_hold'] for r in group]))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    with plt.rc_context({'font.family': 'NanumGothic', 'axes.unicode_minus': False,
                         'font.size': 10, 'text.color': '#142d40', 'axes.labelcolor': '#142d40',
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
        x = np.linspace(0., 110., 1101)
        colors = ['#718396', '#04786f']
        for name, label, style, color in zip(['linear15', 'square10_40'],
                                            ['기존안  ·  15 mm 이후 선형', '제안  ·  10 mm 이후 제곱'],
                                            ['--', '-'], colors):
            left.plot(x, np.minimum(cost(x, *CURVES[name]), CAP), label=label, color=color, ls=style, lw=2.4)
        left.set(xlim=(0, 110), ylim=(0, .1), yticks=[0, .015, .03, .045, .06, .075, .09],
                 xlabel='구간 최대 변위 (mm)', ylabel='누적 감점 크기 (점)')
        left.scatter(50, .03, s=35, color=colors[1], zorder=5)
        left.annotate('50 mm에서 0.03점', (50, .03), xytext=(64, .018), ha='center',
                      arrowprops=dict(arrowstyle='-', color=colors[1]))
        left.legend(frameon=False, loc='upper left')
        left.set_title('한 구간에서 밀린 거리와 감점', pad=12)
        edges = np.arange(10, 71, 10)
        bars = np.diff(cost(edges, *CURVES['square10_40']))
        rect = right.bar(range(len(bars)), bars, width=.65, color=colors[1])
        right.bar_label(rect, labels=[f'{v:.4f}' for v in bars], padding=4, fontsize=9)
        right.set(xticks=range(len(bars)), xticklabels=[f'{a}–{a+10}' for a in edges[:-1]],
                  xlabel='최대 변위의 변화 (mm)', ylabel='추가 감점 크기 (점)', ylim=(0, .024))
        right.set_title('같은 10 mm를 더 밀었을 때의 감점', pad=12)
        for ax in (left, right):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.grid(axis='y', color='#dae3e8')
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6, colors='#395266')
            for spine in ax.spines.values():
                spine.set_color('#a7bbc7')
        fig.savefig(OUT / 'wrap_motion_curve.png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    for scale in (40., 50.):
        for steps in (1, 2, 5, 200):
            d = np.linspace(0., 10.+scale, steps+1)
            assert np.isclose(increments(d, 10., scale).sum(), .03)
        ex = increments([10, 15, 15, 15, 0, 10+scale, 0, 200], 10., scale)
        np.testing.assert_allclose(ex[2:6], [0., 0., 0., .03])
        assert np.isclose(ex.sum(), CAP)
    results = list(compare())
    assert len(results) == 210+30+187
    write('wrap_motion_curve_scenes.csv', results)
    write('wrap_motion_curve_summary.csv', list(aggregate(results)))
    plot()
