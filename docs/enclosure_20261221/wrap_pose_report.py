"""Pose-only diagnostics at 50 Hz. Run after wrap_pose_scan.py."""
import csv
import gzip

import cv2
import numpy as np

from single_wrap import OUT, ROOT, SECOND, write


def key(r, dt=0):
    return r['recording'], r['scene'], r['episode'], int(r['frame']) + dt


def groups(data):
    for model in ('88700', '86650'):
        center = [r for r in data if r['model'] == model and int(r['center_in'])]
        confirmed = [r for r in center if int(r['opposed'])]
        supported = {key(r) for r in confirmed}
        # At time t, use no contact count, force or hand-fill criterion.
        middle = [r for r in center if key(r, -1) in supported and key(r, 1) in supported]
        yield 'center_only', center
        yield 'support_now', confirmed
        yield 'support_before_after', middle
        yield 'support_all_three', [r for r in middle if int(r['opposed'])]
    partial = [r for r in data if r['recording'] == 'model_88700-1796822545955583245'
               and int(r['scene']) == 154 and 86 <= int(r['frame']) <= 98]
    assert len(partial) == 13 and not any(int(r['center_in']) for r in partial)
    yield 'partial_sugar_box_0154', partial


def stats(group, rows):
    n = np.array([int(r['n']) for r in rows])
    e = np.array([float(r['enclosure']) for r in rows])
    eff = np.array([int(r['effective']) for r in rows])
    result = dict(model=rows[0]['model'], group=group, scenes=len({key(r)[:2] for r in rows}),
                  frames=len(n), zero=(n == 0).sum(), one=(n == 1).sum(), two=(n == 2).sum(),
                  n_min=n.min(), n_p05=np.percentile(n, 5), n_median=np.median(n),
                  e_min=e.min(), e_p05=np.percentile(e, 5), e_median=np.median(e),
                  n_at_min_e=n[e.argmin()], min_e_at_min_n=e[n == n.min()].min(),
                  min_e_at_two=e[n == 2].min() if (n == 2).any() else '',
                  effective_min=eff.min(), effective_below_two=(eff < 2).sum())
    examples = [dict(group=group, reason=label, **rows[i]) for label, i in (
        ('min_enclosure', e.argmin()), ('min_pads_then_enclosure', np.lexsort((e, n))[0]))]
    return result, examples


def panel(row, x, y):
    root = ROOT if row['model'] == '88700' else SECOND
    video = root / row['recording'] / f"scene_{int(row['scene']):04d}" / 'shelf_top.mp4'
    capture = cv2.VideoCapture(str(video))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 400
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(row['frame']))
        ok, frame = capture.read()
        assert ok and int(capture.get(cv2.CAP_PROP_POS_FRAMES)) == int(row['frame']) + 1
    finally:
        capture.release()
    box = frame[y-145:y+145, x-185:x+185]
    cell = cv2.copyMakeBorder(box, 0, 68, 0, 0, cv2.BORDER_CONSTANT, value=(32, 30, 25))
    caption = f"Pads {row['n']}     Enclosure {float(row['enclosure']):.4f}"
    info = f"Model {row['model']}    Scene {int(row['scene']):04d}    Frame {row['frame']}"
    for label, base, size, color in ((caption, 316, .64, (251, 251, 250)), (info, 343, .47, (209, 207, 199))):
        cv2.putText(cell, label, (12, base), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    return cell


def main():
    with gzip.open(OUT / 'wrap_pose_frames.csv.gz', 'rt') as f:
        data = list(csv.DictReader(f))
    summary, examples = [], []
    for group, rows in groups(data):
        summary_row, minima = stats(group, rows)
        summary.append(summary_row)
        examples.extend(minima)
    write('wrap_pose_summary.csv', summary)
    write('wrap_pose_minima.csv', examples)
    cv2.setNumThreads(1)
    clips = [(86650, 11, t, 228, 388) for t in (378, 379, 380)]
    clips += [(86650, 16, 47, 390, 369), (86650, 35, 94, 490, 410), (88700, 154, 94, 345, 345)]
    tiles = []
    for model, scene, t, x, y in clips:
        r, = [r for r in data if (int(r['model']), int(r['seed']), int(r['scene']), int(r['frame']))
              == (model, 42, scene, t)]
        tiles.append(panel(r, x, y))
    sheet = np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))
    assert cv2.imwrite(str(OUT / 'wrap_pose_examples.png'), sheet)


if __name__ == '__main__':
    main()
