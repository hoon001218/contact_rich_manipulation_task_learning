"""Check the training reward against archived SciPy intersections without launching Isaac Sim."""
import argparse
import csv
import sys

import numpy as np
import torch

from compare import OUT, collect, pad_offsets, rotate

sys.path.insert(0, str(OUT.parents[1] / 'src/contact_manipulation_symmetric/tests'))
from test_mdp import rewards


def archive():
    with (OUT / 'contact.csv').open() as f:
        scores = {(r['recording'], int(r['scene']), int(r['step'])): float(r['hand_fill'])
                  for r in csv.DictReader(f)}
    rows = []
    for r, data in collect(with_geometry=True):
        if r['scope'] != 'success':
            continue
        pose, center, inv, half, pads, _, _, names, _, _ = data
        points = pose[:, :, :3] + rotate(pose[:, :, 3:], pad_offsets(tuple(names)))
        for t in np.flatnonzero(pads.any(1)):
            key = (r['recording'], int(r['scene']), t)
            rows.append((points[t], center[t, 0], inv[t, 0]*[1., -1., -1., -1.], half[t, 0], scores.pop(key)))
    assert not scores
    return [np.stack(col) for col in zip(*rows)]


@torch.inference_mode()
def verify(device):
    *inputs, reference = archive()
    print('Contact samples', len(reference), flush=True)
    for dtype in (torch.float64, torch.float32):
        args = [torch.as_tensor(x, dtype=dtype, device=device) for x in inputs]
        values = torch.cat([rewards.blocker_enclosure_quality(*batch)
                            for batch in zip(*(x.split(2048) for x in args))])
        error = np.abs(values.cpu().numpy() - reference)
        print(dtype, 'mean / p99 / max absolute error', error.mean(), np.quantile(error, .99), error.max())
        np.testing.assert_allclose(values.cpu().numpy(), reference, atol=1.e-5, rtol=0.)
    if device == 'cuda':
        # Excludes loading the poses from the simulator and the initial JIT.
        args = [x[:2048] for x in args]
        rewards.blocker_enclosure_quality(*args)
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(10)]
        for start, end in pairs:
            start.record()
            rewards.blocker_enclosure_quality(*args)
            end.record()
        torch.cuda.synchronize()
        times = [start.elapsed_time(end) for start, end in pairs]
        print(torch.cuda.get_device_name(), 'batch', len(args[0]), 'median ms', np.median(times), 'ms', times)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    verify(parser.parse_args().device)
