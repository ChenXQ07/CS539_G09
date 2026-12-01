"""Shared settings and helpers of the G09 pipeline P1-P4 (paths, phases, tile I/O, patch grid)."""
import argparse
import json
import os

import numpy as np
from skimage import io

import utils as U  # settings of the segmentation code: data folders, palette, class names

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs')
P1_DIR, P2_DIR, P3_DIR, P4_DIR = (os.path.join(OUT, d) for d in ('p1', 'p2', 'p3', 'p4'))

SEG_MODEL = 'UNetformer'   # segmentation model whose result is exported (P2) and reviewed (P3, P4)
PATCH = 256                # patch / review-region size in pixels
IGNORE = 255               # label value of pixels that are not scored (eroded boundaries, unknown colours)
N_CLASSES = 6
LABELS = U.LABELS          # roads, buildings, low veg., trees, cars, clutter

SPLIT_FILE = os.path.join(P1_DIR, 'split.json')

# The pipeline runs in two phases. 'dev' covers the tiles used while the system was developed
# (error-CNN training tiles and validation tiles). 'test' covers the held-out tiles and is run
# once, after every setting is frozen; it writes its own files and never touches the dev files.
PHASES = {'dev': ['err_train', 'val'], 'test': ['test']}
EVAL_SUBSET = {'dev': 'val', 'test': 'test'}   # the subset a phase reports results on


def phase_from_cli(description):
    """'test' when the script is called with --test, otherwise 'dev'."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--test', action='store_true',
                        help='run on the held-out test tiles (final evaluation, settings frozen)')
    return 'test' if parser.parse_args().test else 'dev'


def tag(phase):
    """Suffix of the files a phase writes."""
    return '' if phase == 'dev' else '_test'


def patch_table(phase):
    """Per-patch error rates and confidence scores written by P3 (one file per phase)."""
    return os.path.join(P3_DIR, 'patches_{}{}.csv'.format(SEG_MODEL, tag(phase)))


def weights_file(model):
    """Best-epoch weights of a segmentation model trained by P2."""
    return os.path.join(P2_DIR, 'weights', '{}_Vaihingen_g09_best.pth'.format(model))


def cnn_weights_file(name):
    """Weights of one error-rate CNN trained by P3."""
    return os.path.join(P3_DIR, 'error_cnn_{}.pth'.format(name))


def export_files(tile):
    """Files of the exported segmentation result of one tile."""
    base = os.path.join(P2_DIR, 'export', SEG_MODEL, 'tile{}'.format(tile))
    return {'prob': base + '_prob.npy', 'pred': base + '_pred.png',
            'color': base + '_pred_color.png', 'meta': base + '_meta.json'}


def load_split():
    with open(SPLIT_FILE, encoding='utf-8') as f:
        return json.load(f)


def read_image(tile):
    """IRRG aerial image, uint8 (H, W, 3): near-infrared, red, green."""
    return np.asarray(io.imread(U.DATA_FOLDER.format(tile)))


def decode_label(rgb):
    """Colour-coded ground truth -> class map (0..5, IGNORE elsewhere) and the number of
    pixels whose colour is not in the palette. Unlike utils.convert_from_color, colours
    outside the palette are not silently turned into class 0."""
    code = rgb[..., 0].astype(np.int32) << 16 | rgb[..., 1].astype(np.int32) << 8 | rgb[..., 2]
    out = np.full(code.shape, IGNORE, np.uint8)
    unknown = 0
    for value, count in zip(*np.unique(code, return_counts=True)):
        cls = U.invert_palette.get((value >> 16, value >> 8 & 255, value & 255))
        if cls is None:
            unknown += int(count)
        elif cls < N_CLASSES:          # class 6 (black, undefined) stays IGNORE
            out[code == value] = cls
    return out, unknown


def read_gt(tile):
    """Eroded ground truth as a class map (0..5); object boundaries are IGNORE."""
    return decode_label(np.asarray(io.imread(U.ERODED_FOLDER.format(tile))))[0]


def _axis(length):
    """Starts of the fewest PATCH-sized windows that cover an axis, spread evenly, and the
    cuts that split each overlap between neighbours in the middle."""
    n = -(-length // PATCH)
    starts = np.round(np.linspace(0, length - PATCH, n)).astype(int).tolist()
    cuts = [0] + [(starts[i] + PATCH + starts[i + 1]) // 2 for i in range(n - 1)] + [length]
    return starts, cuts


def grid(height, width):
    """Patches of a tile as (row, col, r0, r1, c0, c1).
    (row, col) is the top-left corner of a PATCH x PATCH window; the windows cover the whole
    tile, so neighbours overlap by a few pixels when the size is not a multiple of PATCH.
    [r0, r1) x [c0, c1) is the window's review region: the regions do not overlap, each lies
    inside its window, and together they make up the whole tile."""
    rows, row_cuts = _axis(height)
    cols, col_cuts = _axis(width)
    return [(r, c, row_cuts[i], row_cuts[i + 1], col_cuts[j], col_cuts[j + 1])
            for i, r in enumerate(rows) for j, c in enumerate(cols)]


def tile_maps(tile):
    """Exported segmentation of one tile with its ground truth: probabilities (6, H, W) float32,
    predicted classes, ground truth, scored-pixel mask and error mask (all (H, W))."""
    files = export_files(tile)
    prob = np.load(files['prob']).astype(np.float32)
    pred = np.asarray(io.imread(files['pred']))
    gt = read_gt(tile)
    valid = gt != IGNORE
    return prob, pred, gt, valid, valid & (pred != gt)
