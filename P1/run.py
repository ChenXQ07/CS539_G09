"""P1 - fix the data split, then cut the patch grid, and check the data.

Writes outputs/p1/split.json (tile ids), patches.csv and check_report.md. The patches
are cut after the split, tile by tile, so no patch crosses subsets. patches.csv gives the
top-left corner (row, col) of every 256x256 patch and its review region [r0, r1) x [c0, c1)
(see g09_common.grid).
"""
import csv
import glob
import json
import os
import random
import re

import numpy as np
from skimage import io

import g09_common as C
import utils as U

SEED = 0                             # seed of the tile shuffle
TEST_IDS = ['5', '15', '21', '30']   # the project's test tiles, kept for the final evaluation


def ids_in(pattern):
    """Tile ids of the files matching a '...area{}...' path pattern."""
    rx = re.compile(re.escape(os.path.basename(pattern)).replace(r'\{\}', r'(\d+)') + '$')
    found = (rx.match(os.path.basename(f)) for f in glob.glob(pattern.format('*')))
    return sorted((m.group(1) for m in found if m), key=int)


def auc(score, positive):
    """Probability that a positive pixel scores higher than a negative one (rank AUC)."""
    hist_p = np.bincount(score[positive], minlength=256).astype(np.float64)
    hist_n = np.bincount(score[~positive], minlength=256).astype(np.float64)
    below = np.cumsum(hist_n) - hist_n
    return float(((below + 0.5 * hist_n) * hist_p).sum() / (hist_p.sum() * hist_n.sum()))


def check_tile(tile):
    img = C.read_image(tile)
    full, unknown_full = C.decode_label(np.asarray(io.imread(U.LABEL_FOLDER.format(tile))))
    ero, unknown_ero = C.decode_label(np.asarray(io.imread(U.ERODED_FOLDER.format(tile))))
    row = {'tile': tile, 'height': img.shape[0], 'width': img.shape[1],
           'same_shape': img.shape[:2] == full.shape == ero.shape and img.shape[2] == 3,
           'unknown_colours': unknown_full + unknown_ero,
           'ignore_frac': float((ero == C.IGNORE).mean()),
           'eroded_vs_full_mismatch': int(((ero != C.IGNORE) & (ero != full)).sum()),
           'empty_image_px': int((img.max(axis=2) == 0).sum()),
           'class_px': np.bincount(full[full < C.N_CLASSES], minlength=C.N_CLASSES).tolist()}

    # Alignment: vegetation labels should line up with high NDVI (band 0 = NIR, band 1 = red).
    # The AUC of NDVI for vegetation vs. the rest must be highest with no shift.
    nir, red = img[..., 0].astype(np.float32), img[..., 1].astype(np.float32)
    ndvi = np.round(((nir - red) / (nir + red + 1e-6) + 1) * 127.5).astype(np.int64)
    veg = (full == 2) | (full == 3)
    known = full != C.IGNORE
    row['ndvi_auc'] = auc(ndvi[known], veg[known])
    for s in (16, 64):   # shift the label by s pixels along rows, then along columns
        a = auc(ndvi[s:][known[:-s]], veg[:-s][known[:-s]])
        b = auc(ndvi[:, s:][known[:, :-s]], veg[:, :-s][known[:, :-s]])
        row['ndvi_auc_shift{}'.format(s)] = (a + b) / 2
    return row


def main():
    print('P1: splitting the labelled tiles, checking the data, cutting the patch grid')
    os.makedirs(C.P1_DIR, exist_ok=True)

    # 1. one image and one eroded ground truth for every labelled tile
    labelled = ids_in(U.LABEL_FOLDER)
    assert labelled == ids_in(U.ERODED_FOLDER), 'full and eroded ground truth do not cover the same tiles'
    assert set(labelled) <= set(ids_in(U.DATA_FOLDER)), 'a labelled tile has no image'
    assert len(labelled) == 16, 'expected 16 labelled tiles, found {}'.format(len(labelled))
    assert set(TEST_IDS) <= set(labelled)

    # 2. split by tile first: 4 test, 2 validation, 10 training (8 segmentation + 2 error-CNN)
    rest = [t for t in labelled if t not in TEST_IDS]
    random.Random(SEED).shuffle(rest)
    by_int = lambda ids: sorted(ids, key=int)
    split = {'seed': SEED, 'patch': C.PATCH,
             'test': by_int(TEST_IDS), 'val': by_int(rest[:2]), 'train': by_int(rest[2:]),
             'err_train': by_int(rest[2:4]), 'seg_train': by_int(rest[4:])}
    subset_of = {t: s for s in ('test', 'val', 'err_train', 'seg_train') for t in split[s]}
    assert len(subset_of) == 16 and len(split['train']) == 10
    with open(C.SPLIT_FILE, 'w', encoding='utf-8') as f:
        json.dump(split, f, indent=1)

    # 3. per-tile checks, then the patch grid
    rows = [check_tile(t) for t in labelled]
    n_patches = {}
    with open(os.path.join(C.P1_DIR, 'patches.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'tile', 'row', 'col', 'size', 'r0', 'r1', 'c0', 'c1'])
        for r in rows:
            cells = C.grid(r['height'], r['width'])
            n_patches[r['tile']] = len(cells)
            w.writerows([subset_of[r['tile']], r['tile'], y, x, C.PATCH, *region] for y, x, *region in cells)

    # 4. report
    problems = [r['tile'] for r in rows if not r['same_shape'] or r['unknown_colours']
                or r['eroded_vs_full_mismatch'] or r['ndvi_auc'] <= r['ndvi_auc_shift16']]
    lines = ['# P1 data check', '',
             '- labelled tiles: {} (image, ground truth and eroded ground truth all present)'.format(len(labelled)),
             '- test {} | val {} | seg_train {} | err_train {}  (shuffle seed {})'.format(
                 split['test'], split['val'], split['seg_train'], split['err_train'], SEED),
             '- tiles failing a check: {}'.format(problems or 'none'), '',
             '| tile | subset | H x W | patches | same shape | unknown colours | eroded != full | ignore % | empty image px | NDVI AUC (shift 0 / 16 / 64 px) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('| {} | {} | {} x {} | {} | {} | {} | {} | {:.2f} | {} | {:.3f} / {:.3f} / {:.3f} |'.format(
            r['tile'], subset_of[r['tile']], r['height'], r['width'], n_patches[r['tile']],
            'yes' if r['same_shape'] else 'NO', r['unknown_colours'], r['eroded_vs_full_mismatch'],
            100 * r['ignore_frac'], r['empty_image_px'],
            r['ndvi_auc'], r['ndvi_auc_shift16'], r['ndvi_auc_shift64']))
    lines += ['', '| subset | tiles | patches | ' + ' | '.join(C.LABELS) + ' (% of pixels) |',
              '|---|---|---|' + '---|' * C.N_CLASSES]
    for s in ('seg_train', 'err_train', 'val', 'test'):
        px = np.sum([r['class_px'] for r in rows if subset_of[r['tile']] == s], axis=0)
        lines.append('| {} | {} | {} | {} |'.format(
            s, len(split[s]), sum(n_patches[t] for t in split[s]),
            ' | '.join('{:.2f}'.format(v) for v in 100 * px / px.sum())))
    with open(os.path.join(C.P1_DIR, 'check_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    assert not problems, 'data check failed for tiles {}'.format(problems)


if __name__ == '__main__':
    main()
