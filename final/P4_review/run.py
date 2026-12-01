"""P4 - pick review regions under an area budget, compare the two rankings, draw the maps.

    python -m P4_review.run           validation tiles   -> outputs/p4/val/
    python -m P4_review.run --test    held-out test tiles -> outputs/p4/test/

Both rankings (confidence baseline, error-rate CNN) use the same segmentation prediction, the
same candidate regions and the same budget: a fraction of the tile's scored area. A candidate
is the review region of a 256x256 patch (P1 grid): the regions do not overlap and together
cover the whole tile; a region gets the score of its patch. Regions are taken from the highest
score down while the selected scored area stays within the budget; the area actually selected
is recorded.
    error coverage = wrong pixels inside the selected regions / wrong pixels in the whole tile
(reported as not applicable when the tile has no wrong pixel).
The CNN scores of all seeds from P3 are read; the maps use the first seed.
Writes coverage.json, coverage.md, coverage_curve.png (+ .csv), review_map_tile<id>.png and
compare_tile<id>.png (+ .json describing the marked errors).
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from scipy import ndimage

import g09_common as C
import utils as U

BUDGET = 0.10   # share of a tile's scored area that can be reviewed
# ranking -> its column in the patch table (None: random order, averaged over many draws)
SCORE_OF = {'conf_score': 'conf_score', 'cnn_score': 'cnn_score', 'conf_all': 'conf_all',
            'err_rate': 'oracle', 'random': None}
RANKINGS = ['cnn_score', 'conf_score']   # the two rankings drawn on the maps

plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.titlesize': 11, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
                     'figure.facecolor': '#fcfcfb', 'axes.edgecolor': '#52514e', 'text.color': '#0b0b0b'})
NAMES = {'conf_score': 'Confidence ranking (baseline)', 'cnn_score': 'Error-CNN ranking',
         'conf_all': 'Confidence ranking, mean over all pixels of the patch',
         'err_rate': 'True error-rate ranking (upper bound)', 'random': 'Random ranking (expected)'}
SHORT = {'conf_score': 'confidence ranking', 'cnn_score': 'error-CNN ranking'}
COLORS = {'conf_score': '#2a78d6', 'cnn_score': '#eb6834', 'err_rate': '#52514e', 'random': '#8a8983'}
ERROR_RED = '#e34948'
BLUES = LinearSegmentedColormap.from_list('blues', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf',
                                                    '#184f95', '#0d366b'])
BLUES.set_bad('#e4e3df')
CASING = [pe.Stroke(linewidth=4, foreground='white'), pe.Normal()]
BIG = {'font.size': 13, 'axes.titlesize': 13.5}   # text of the wide tile figures, readable at page width


def out_dir(phase):
    return os.path.join(C.P4_DIR, C.EVAL_SUBSET[phase])


def load_tables(phase):
    """Patch table of the evaluation tiles (with the CNN score of the first seed and the true
    error rate of every region) and the score table of every CNN seed."""
    tiles = C.load_split()[C.EVAL_SUBSET[phase]]
    score_files = sorted(glob.glob(os.path.join(C.P3_DIR, 'cnn_scores_seed[0-9]{}.csv'.format(C.tag(phase)))))
    assert score_files, 'no CNN scores found: run P3_error.train_cnn first'
    seeds = [pd.read_csv(p, dtype={'tile': str}) for p in score_files]
    table = pd.read_csv(C.patch_table(phase), dtype={'tile': str})
    table = table[table.tile.isin(tiles)].reset_index(drop=True)
    for s in seeds:   # same candidate regions, in the same order, for every ranking
        assert s[['tile', 'row', 'col']].equals(table[['tile', 'row', 'col']]), 'CNN scores do not match the patch table'
    table['cnn_score'] = seeds[0].cnn_score
    table['oracle'] = table.region_err / table.region_valid.clip(lower=1)   # true error rate of the region
    for _, d in table.groupby('tile'):   # the regions make up the whole tile
        assert d.region_valid.sum() == d.tile_valid.iloc[0] and d.region_err.sum() == d.tile_err.iloc[0]
    return tiles, table, seeds, score_files


# ---------------------------------------------------------------- selection and coverage

def select(d, score, frac):
    """Positions (in d) of the regions reviewed with a budget of frac x the tile's scored area."""
    order = np.lexsort((d.col.values, d.row.values, -np.asarray(score, dtype=float)))
    return order[np.cumsum(d.region_valid.values[order]) <= frac * d.tile_valid.iloc[0]]


def tile_result(d, picked, frac):
    tile_valid, tile_err = int(d.tile_valid.iloc[0]), int(d.tile_err.iloc[0])
    selected, covered = int(d.region_valid.values[picked].sum()), int(d.region_err.values[picked].sum())
    return {'regions': len(picked), 'budget_px': frac * tile_valid, 'selected_px': selected,
            'selected_frac': selected / tile_valid, 'covered_err': covered, 'tile_err': tile_err,
            'tile_valid': tile_valid, 'coverage': covered / tile_err if tile_err else None}


def compare(table, score_of, frac, n_random=2000):
    """{method: {tile: result, 'all': pooled result}}. score_of maps a method to a column of
    table, or to None for the random ranking (averaged over n_random orders)."""
    rng = np.random.default_rng(0)
    out = {}
    for method, column in score_of.items():
        res = {}
        for tile, d in table.groupby('tile', sort=False):
            if column is not None:
                res[tile] = tile_result(d, select(d, d[column], frac), frac)
            else:
                runs = [tile_result(d, select(d, rng.random(len(d)), frac), frac) for _ in range(n_random)]
                res[tile] = {k: (None if runs[0][k] is None else float(np.mean([r[k] for r in runs])))
                             for k in runs[0]}
        scored = [r for r in res.values() if r['coverage'] is not None]
        res['all'] = {'regions': sum(r['regions'] for r in res.values()),
                      'selected_frac': sum(r['selected_px'] for r in res.values())
                      / sum(r['tile_valid'] for r in res.values()),
                      'coverage': (sum(r['covered_err'] for r in scored) / sum(r['tile_err'] for r in scored)
                                   if scored else None)}
        out[method] = res
    return out


def fmt(result):
    if result['coverage'] is None:
        return 'n/a'
    return '{:.1f}% ({:.1f}% of area, {:.0f} regions)'.format(
        100 * result['coverage'], 100 * result['selected_frac'], result['regions'])


# ---------------------------------------------------------------- figures

def gray(image):
    """Pale grey version of the aerial image, as a background for overlays."""
    return 0.55 * image.mean(axis=2) + 0.45 * 255


def error_overlay(err):
    rgba = np.zeros(err.shape + (4,))
    rgba[err] = matplotlib.colors.to_rgba(ERROR_RED, 0.95)
    return rgba


def outline(ax, d, picked, method, offset=(0, 0)):
    inset = 0 if method == 'cnn_score' else 9      # keeps both outlines visible on a shared region
    for r0, r1, c0, c1 in d[['r0', 'r1', 'c0', 'c1']].values[picked]:
        ax.add_patch(Rectangle((c0 - offset[1] + inset, r0 - offset[0] + inset), c1 - c0 - 2 * inset,
                               r1 - r0 - 2 * inset, fill=False, edgecolor=COLORS[method], linewidth=2.2,
                               linestyle='-' if method == 'cnn_score' else (0, (4, 2)), path_effects=CASING,
                               clip_on=True))


def region_legend():
    handles = [Patch(color=ERROR_RED, label='wrong pixels')]
    handles += [Line2D([], [], color=COLORS[m], linewidth=2.2, linestyle='-' if m == 'cnn_score' else '--',
                       label='picked by ' + SHORT[m]) for m in RANKINGS]
    return handles


def bare(ax, title):
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def review_map(tile, d, picks, folder):
    """Whole tile: wrong pixels with the selected regions, and the patch scores put back by coordinate."""
    _, _, _, _, err = C.tile_maps(tile)
    image = C.read_image(tile)
    height, width = err.shape
    columns = ['oracle'] + RANKINGS
    plt.rcParams.update(BIG)
    fig, axes = plt.subplots(1, 1 + len(columns), figsize=(4.3 * (1 + len(columns)), 4.3 * height / width + 0.9),
                             constrained_layout=True)
    axes[0].imshow(gray(image), cmap='gray', vmin=0, vmax=255)
    axes[0].imshow(error_overlay(err))
    for method in RANKINGS:
        outline(axes[0], d, picks[method], method)
    bare(axes[0], 'Tile {}: errors, review regions ({:.0f}%)'.format(tile, 100 * BUDGET))
    axes[0].legend(handles=region_legend(), loc='upper center', bbox_to_anchor=(0.5, -0.01),
                   ncol=1, frameon=False)
    titles = {'oracle': 'True error rate of each region', 'cnn_score': 'Error rate predicted by the CNN',
              'conf_score': 'Confidence score, mean (1 - max prob.)'}
    for ax, column in zip(axes[1:], columns):
        heat = np.full((height, width), np.nan)
        for r0, r1, c0, c1, v in zip(d.r0, d.r1, d.c0, d.c1, d[column]):
            heat[r0:r1, c0:c1] = v
        im = ax.imshow(heat, cmap=BLUES, vmin=0, vmax=float(np.ceil(d[column].max() * 20) / 20))
        if column in picks:
            outline(ax, d, picks[column], column)
        bare(ax, titles[column])
        fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.04, pad=0.02, aspect=30)
    fig.savefig(os.path.join(folder, 'review_map_tile{}.png'.format(tile)))
    plt.close(fig)


def largest_error_blob(err, gt, pred, regions):
    """Largest connected group of wrong pixels inside one of the given regions (r0, r1, c0, c1)."""
    best = None
    for r, r1, c, c1 in regions:
        labels, n = ndimage.label(err[r:r1, c:c1], structure=np.ones((3, 3)))
        if not n:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        k = int(sizes.argmax()) + 1
        if best is None or sizes[k - 1] > best['pixels']:
            ys, xs = np.nonzero(labels == k)
            where = (r + ys, c + xs)
            best = {'pixels': int(sizes[k - 1]), 'region': [int(r), int(r1), int(c), int(c1)],
                    'center': [float(r + (ys.min() + ys.max()) / 2), float(c + (xs.min() + xs.max()) / 2)],
                    'radius': float(min(max(np.ptp(ys), np.ptp(xs)) / 2 + 22, 115)),
                    'truth': C.LABELS[np.bincount(gt[where], minlength=C.N_CLASSES).argmax()],
                    'predicted': C.LABELS[np.bincount(pred[where], minlength=C.N_CLASSES).argmax()]}
    return best


def comparison(tile, d, picks, main, folder, cells=3):
    """One area side by side: image, ground truth, prediction, review regions.
    Marks one error that the regions of the ranking `main` contain (1) and one they miss (2)."""
    prob, pred, gt, _, err = C.tile_maps(tile)
    image = C.read_image(tile)
    regions = [tuple(v) for v in d[['r0', 'r1', 'c0', 'c1']].values.tolist()]
    picked = {m: {regions[i] for i in p} for m, p in picks.items()}
    rows, cols = sorted(d.r0.unique()), sorted(d.c0.unique())
    n_err = dict(zip(regions, d.region_err))

    # the block of cells x cells regions where the reviewed and the missed errors are both large
    best = None
    for i in range(len(rows) - cells + 1):
        for j in range(len(cols) - cells + 1):
            block = [g for g in regions if rows[i] <= g[0] <= rows[i + cells - 1]
                     and cols[j] <= g[2] <= cols[j + cells - 1]]
            found = sum(n_err[b] for b in block if b in picked[main])
            missed = sum(n_err[b] for b in block if b not in picked[main])
            if best is None or min(found, missed) > best[0]:
                best = (min(found, missed), block)
    block = best[1]
    r0, r1 = min(g[0] for g in block), max(g[1] for g in block)
    c0, c1 = min(g[2] for g in block), max(g[3] for g in block)
    marks = {'1': largest_error_blob(err, gt, pred, [b for b in block if b in picked[main]]),
             '2': largest_error_blob(err, gt, pred, [b for b in block if b not in picked[main]])}
    rank = {m: dict(zip(regions, pd.Series(-d[m].values).rank(method='min').astype(int))) for m in picks}
    score = {m: dict(zip(regions, d[m].values)) for m in list(picks) + ['oracle']}
    max_prob = prob.max(axis=0)
    for mark in marks.values():
        if mark:
            region = tuple(mark['region'])
            a, b, c, e = region
            wrong = err[a:b, c:e]
            mark['selected_by'] = [SHORT[m] for m in picks if region in picked[m]]
            mark['region_true_error_rate'] = float(score['oracle'][region])
            mark['region_scores'] = {m: float(score[m][region]) for m in picks}
            mark['region_ranks'] = {m: int(rank[m][region]) for m in picks}
            # how sure the segmentation model was on the wrong pixels of this region
            mark['mean_max_prob_on_wrong_pixels'] = float(max_prob[a:b, c:e][wrong].mean())
    crop = np.s_[r0:r1, c0:c1]
    gt_rgb = U.convert_to_color(np.where(gt == C.IGNORE, 6, gt))
    plt.rcParams.update(BIG)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), constrained_layout=True)
    axes[0].imshow(image[crop])
    bare(axes[0], 'Image (NIR, red, green)')
    axes[1].imshow(gt_rgb[crop])
    bare(axes[1], 'Ground truth (black: not scored)')
    axes[2].imshow(U.convert_to_color(pred)[crop])
    bare(axes[2], 'Segmentation ({})'.format('UNetFormer' if C.SEG_MODEL == 'UNetformer' else C.SEG_MODEL))
    axes[3].imshow(gray(image[crop]), cmap='gray', vmin=0, vmax=255)
    axes[3].imshow(error_overlay(err[crop]))
    for method, p in picks.items():
        keep = np.array([i for i in p if regions[i] in block], dtype=int)
        outline(axes[3], d, keep, method, offset=(r0, c0))
    bare(axes[3], 'Review regions and wrong pixels')
    for ax in axes:
        ax.set_xlim(-0.5, c1 - c0 - 0.5)
        ax.set_ylim(r1 - r0 - 0.5, -0.5)
        for number, mark in marks.items():
            if not mark:
                continue
            y, x = mark['center'][0] - r0, mark['center'][1] - c0
            ax.add_patch(Circle((x, y), mark['radius'], fill=False, edgecolor='black', linewidth=1.6,
                                path_effects=CASING))
            ax.annotate(number, (x, y), xytext=(x, max(y - mark['radius'] - 6, 14)), ha='center', va='bottom',
                        fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='black', linewidth=0.8))
    classes = [Patch(facecolor=np.array(U.palette[i]) / 255, edgecolor='#52514e', label=C.LABELS[i])
               for i in range(C.N_CLASSES)]
    fig.legend(handles=classes + region_legend(), loc='outside lower center', ncol=5, frameon=False)
    path = os.path.join(folder, 'compare_tile{}.png'.format(tile))
    fig.savefig(path)
    plt.close(fig)
    info = {'tile': tile, 'crop_r0_r1_c0_c1': [int(r0), int(r1), int(c0), int(c1)], 'main_method': SHORT[main],
            'regions_in_tile': len(regions), 'found_1': marks['1'], 'missed_2': marks['2']}
    with open(path[:-4] + '.json', 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)
    return info


def coverage_curve(table, seeds, subset, folder):
    budgets = np.arange(0.02, 0.5001, 0.01)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    curves = {m: [compare(table, {m: c}, b, n_random=200)[m]['all']['coverage'] for b in budgets]
              for m, c in SCORE_OF.items() if m in COLORS}
    # CNN: mean over the seeds, single seeds as thin lines
    per_seed = [[compare(s, {'cnn_score': 'cnn_score'}, b)['cnn_score']['all']['coverage'] for b in budgets]
                for s in seeds]
    for curve in per_seed:
        ax.plot(100 * budgets, 100 * np.array(curve), color=COLORS['cnn_score'], linewidth=0.8, alpha=0.45)
    curves['cnn_score'] = np.mean(per_seed, axis=0)
    for method, curve in curves.items():
        reference = method in ('err_rate', 'random')
        label = NAMES[method] + (', mean of {} seeds'.format(len(seeds)) if method == 'cnn_score' else '')
        ax.plot(100 * budgets, 100 * np.array(curve), color=COLORS[method], linewidth=1.4 if reference else 2,
                linestyle={'err_rate': '--', 'random': ':'}.get(method, '-'), label=label)
    ax.axvline(100 * BUDGET, color='#8a8983', linewidth=0.8)
    ax.text(100 * BUDGET + 0.6, 2, '{:.0f}% budget'.format(100 * BUDGET), color='#52514e', fontsize=9)
    ax.set_xlabel('Review budget (% of scored area)')
    ax.set_ylabel('Error coverage (%)')
    ax.set_title('{} tiles pooled: reviewed area vs. wrong pixels covered'.format(
        {'val': 'Validation', 'test': 'Test'}[subset]))
    ax.set_xlim(0, 51)
    ax.set_ylim(0, 100)
    ax.grid(color='#e4e3df', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right')
    fig.savefig(os.path.join(folder, 'coverage_curve.png'))
    plt.close(fig)
    curve_table = pd.DataFrame({'budget': budgets, **{m: np.asarray(c, dtype=float) for m, c in curves.items()}})
    for i, curve in enumerate(per_seed):
        curve_table['cnn_seed{}'.format(i)] = curve
    curve_table.round(5).to_csv(os.path.join(folder, 'coverage_curve.csv'), index=False)


# ---------------------------------------------------------------- main

def main(phase='dev'):
    subset = C.EVAL_SUBSET[phase]
    folder = out_dir(phase)
    print('P4: selecting the review regions of the {} tiles, comparing the rankings, drawing the maps'.format(subset))
    os.makedirs(folder, exist_ok=True)
    tiles, table, seeds, score_files = load_tables(phase)

    # coverage table
    results = compare(table, SCORE_OF, BUDGET)
    cnn_seeds = [compare(s, {'cnn_score': 'cnn_score'}, BUDGET)['cnn_score'] for s in seeds]
    pooled = [100 * s['all']['coverage'] for s in cnn_seeds]
    report = {'model': C.SEG_MODEL, 'subset': subset, 'tiles': tiles, 'budget': BUDGET,
              'scores': [os.path.relpath(p, C.ROOT).replace(os.sep, '/') for p in score_files],
              'results': results, 'cnn_seeds': cnn_seeds,
              'cnn_seed_summary': {'mean': float(np.mean(pooled)), 'min': float(min(pooled)), 'max': float(max(pooled))}}
    lines = ['| Ranking | ' + ' | '.join('tile {}'.format(t) for t in tiles) + ' | pooled |',
             '|---|' + '---|' * (len(tiles) + 1)]
    for method, res in results.items():
        name = NAMES[method] + (', seed 0 (drawn on the maps)' if method == 'cnn_score' else '')
        lines.append('| {} | {} |'.format(name, ' | '.join(fmt(res[t]) for t in tiles + ['all'])))
    lines.append('| Error-CNN ranking, {} seeds | {} | mean {:.1f}% (range {:.1f}-{:.1f}%) |'.format(
        len(cnn_seeds), ' | '.join('mean {:.1f}%'.format(100 * np.mean([s[t]['coverage'] for s in cnn_seeds]))
                                    for t in tiles), np.mean(pooled), min(pooled), max(pooled)))
    with open(os.path.join(folder, 'coverage.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # figures; the comparison figure follows the ranking that covers more errors
    main_ranking = max(RANKINGS, key=lambda m: results[m]['all']['coverage'] or 0)
    report['marked_errors'] = []
    for tile, d in table.groupby('tile', sort=False):
        picks = {m: select(d, d[m], BUDGET) for m in RANKINGS}
        review_map(tile, d, picks, folder)
        report['marked_errors'].append(comparison(tile, d, picks, main_ranking, folder))
    coverage_curve(table, seeds, subset, folder)
    with open(os.path.join(folder, 'coverage.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1)


if __name__ == '__main__':
    main(C.phase_from_cli(__doc__.split('\n')[0]))
