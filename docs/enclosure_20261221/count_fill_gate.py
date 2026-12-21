"""Offline replay: number of pads on the Blocker and unweighted hand enclosure."""
import csv
from collections import defaultdict

import numpy as np

from simple_gate import OUT, TIP, analyze, hand_fill, intervals, read, write

THRESHOLDS = (.00,.15,.20,.25,.30,.35,.40,.45,.50)
SHOW = {(2,.20),(2,.30),(3,.20),(3,.25),(3,.30),(4,.20)}


def rules(pads, f, sl, names, resets, b):
    n = pads.sum(axis=1)
    tips = (n > 0) & (n==pads[:, TIP].sum(axis=1))
    fill = hand_fill(pads, f, sl, names, b)
    assert np.isfinite(fill).all() and fill.max()<=1.00001
    non_tip=n-pads[:,TIP].sum(1)
    # Capping all fingertips at one only for eligibility leaves the reward
    # multiplier intact. At threshold 2 it means >=2 pads with >=1 non-tip.
    grouped = non_tip + (n>non_tip)
    for kind,number,counts in [('all',n,(2,3,4)),('non_tip',non_tip,(1,2,3)),('tips_as_one',grouped,(2,3))]:
        for count in counts:
            for threshold in THRESHOLDS:
                now=(number>=count) & (fill>=threshold)
                both=intervals(now) & ~resets
                for timing, allow in [('both',both),('current',now)]:
                    yield (kind,timing, count, threshold, int((intervals(tips)&allow&~resets).sum())),allow


def summarize():
    scenes = []
    by = defaultdict(list)
    early = read(OUT/'wrap_gate_early.csv')
    for r in analyze(rules):
        kind,timing, count, threshold, both_tips = r.pop('rule')
        r.update(pad_set=kind,timing=timing, min_count=count, min_fill=threshold, both_tip_only=both_tips)
        if r['scope']=='early':
            r['same_attempt_success']=int(early[r['recording'],str(r['scene'])]['same_attempt_success'])
        else:
            r['same_attempt_success']=''
        by[r['model'],r['scope'],kind,timing,count,threshold].append(r)
        if timing=='both' and (count,threshold) in SHOW and (kind=='all' or count==2):
            scenes.append(r)
    write('count_fill_scenes.csv', scenes)
    for (model,scope,kind,timing,count,threshold),s in sorted(by.items()):
        allowed = [r for r in s if r['eligible']]
        def nums(k):
            return [r[k] for r in s if r[k]!='']
        def mean(k):
            return np.mean(nums(k)) if nums(k) else ''
        delay = nums('first_delay_ms')
        yield dict(model=model,scope=scope,pad_set=kind,timing=timing,min_count=count,min_fill=threshold,
                   scenes=len(s),eligible=len(allowed),delay_ms=np.median(delay) if delay else '',
                   eligible_steps=sum(nums('samples')),tips_only_steps=sum(nums('tip_only')),
                   tips_only_scenes=sum(x>0 for x in nums('tip_only')),both_tip_only=sum(nums('both_tip_only')),
                   no_strong_pair=sum(nums('no_strong_pair')),
                   positive_steps=sum(nums('original_positive')),kept_steps=sum(nums('kept_positive')),
                   positive_scenes=sum(x>0 for x in nums('original_positive')),
                   kept_scenes=sum(x>0 for x in nums('kept_positive')),
                   clearance_mean_share=mean('clearance_ratio'),relocation_mean_share=mean('relocation_ratio'),
                   eligible_successes=sum(r['same_attempt_success'] for r in allowed) if scope=='early' else '')


def sugar():
    with (OUT/'contact.csv').open() as f:
        r=[x for x in csv.DictReader(f) if x['recording']=='model_88700-1796822545955583245' and x['scene']=='154']
    lookup={int(x['step']): x for x in r}
    assert all(k in lookup for k in range(50,63))
    for t in range(50,63):
        x=lookup[t]
        yield dict(frame=t+36,n=x['n'],hand_fill=x['hand_fill'],
                   **{f'eligible_3pads_{p}pct':int(t>50 and all(int(lookup[k]['n'])>=3 and
                      float(lookup[k]['hand_fill'])>=p/100 for k in (t-1,t))) for p in (15,20,25,30)})


if __name__=='__main__':
    tab=list(summarize())
    assert len(tab)==6*2*8*len(THRESHOLDS)
    ref=read(OUT/'wrap_gate_early.csv')
    for row in tab:
        if row['pad_set']=='all' and row['model']==88700 and row['scope']=='win' and row['timing']=='both' and row['min_count']==3 and row['min_fill']==.3:
            assert (row['eligible'],row['tips_only_steps'],row['eligible_steps'])==(189,10,2579)
        if row['scope']=='early':
            assert row['scenes']==len(ref)
    write('count_fill_summary.csv',tab)
    write('count_fill_sugar.csv',list(sugar()))
