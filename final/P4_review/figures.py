"""P4 - report figures and analysis numbers that P4_review.run does not produce.

    python -m P4_review.figures

Reads the saved outputs of P2-P4 (validation and test phase) and writes to outputs/p4/:
    training_curves.png   training evidence of both neural stages (loss and validation curves)
    trace_tile<id>.png    one test patch followed through the three stages (+ trace.json)
    score_scatter.png     review score vs. true error rate of every test patch
    analysis.json         where the segmentation errors are and how confident the model was on them
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

import g09_common as C
import utils as U
from P4_review import run as R

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE = R.COLORS['conf_score'], R.COLORS['cnn_score']
SEG_MODELS = {'UNetformer': 'UNetFormer', 'ResNet': 'ResNet-50 U-Net', 'ViT': 'ViT-B/16 FPN'}
CONFIDENT = 0.9   # a wrong pixel is "confidently wrong" when its max class probability is at least this


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def clean(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- training evidence

def seg_loss_log(model):
    """Mini-batch losses that train.py printed every 100 iterations: (epoch position, loss)."""
    path = sorted(glob.glob(os.path.join(C.P2_DIR, 'log', '{}_Vaihingen_g09_Train_*.log'.format(model))))[-1]
    pattern = re.compile(r'Train \(epoch (\d+)/\d+\) \[(\d+)/(\d+) .*?Loss: ([\d.]+)')
    with open(path, encoding='utf-8', errors='replace') as f:
        rows = [pattern.search(line) for line in f]
    rows = [(int(m.group(1)), int(m.group(1)) - 1 + int(m.group(2)) / int(m.group(3)), float(m.group(4)))
            for m in rows if m]
    return pd.DataFrame(rows, columns=['epoch', 'position', 'loss'])


def training_curves():
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0), constrained_layout=True)

    # (a) segmentation training loss
    ax = axes[0, 0]
    log = seg_loss_log(C.SEG_MODEL)
    ax.scatter(log.position, log.loss, s=7, color='#b9b8b2', linewidths=0, label='logged mini-batch (every 100th)')
    mean = log.groupby('epoch').loss.mean()
    ax.plot(mean.index - 0.5, mean.values, color=INK, linewidth=2, label='mean per epoch')
    history = load(os.path.join(C.P2_DIR, 'weights', '{}_Vaihingen_g09_history.json'.format(C.SEG_MODEL)))
    for milestone in history['args']['milestones']:
        ax.axvline(milestone, color=MUTED, linewidth=0.8, linestyle=':')
        ax.text(milestone + 0.4, 0.97, 'lr ×0.1', color=MUTED, fontsize=8, va='top',
                transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, 50)
    ax.set_xlabel('Epoch (1000 iterations each)')
    ax.set_ylabel('Cross-entropy loss')
    ax.set_title('(a) Stage 1, UNetFormer: training loss')
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.86), facecolor='white', edgecolor='none', framealpha=0.9)
    clean(ax)

    # (b) validation mIoU of the three segmentation models
    ax = axes[0, 1]
    styles = {'UNetformer': dict(color=INK, linewidth=2), 'ResNet': dict(color=MUTED, linewidth=1.2, linestyle='--'),
              'ViT': dict(color=MUTED, linewidth=1.2, linestyle=':')}
    for model, name in SEG_MODELS.items():
        h = load(os.path.join(C.P2_DIR, 'weights', '{}_Vaihingen_g09_history.json'.format(model)))['history']
        epochs, miou = [x['epoch'] for x in h], [x['mIoU'] for x in h]
        ax.plot(epochs, miou, label=name, **styles[model])
        if model == C.SEG_MODEL:
            best = int(np.argmax(miou))
            ax.scatter([epochs[best]], [miou[best]], s=46, color=INK, zorder=3, edgecolors='white', linewidths=1.5)
            ax.annotate('best epoch {}: {:.4f}\n(weights used downstream)'.format(epochs[best], miou[best]),
                        (epochs[best], miou[best]), xytext=(39, 0.745), ha='center',
                        fontsize=8.5, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=0.8))
    ax.set_xlim(0, 50)
    ax.set_ylim(0.6, 0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation mIoU (tiles 3, 32)')
    ax.set_title('(b) Stage 1: validation mIoU after every epoch')
    ax.legend(frameon=False, loc='lower right')
    clean(ax)

    # (c, d) error-rate CNN
    runs = [load(p) for p in sorted(glob.glob(os.path.join(C.P3_DIR, 'cnn_metrics_seed[0-9].json')))]
    ax = axes[1, 0]
    for i, run in enumerate(runs):
        h = run['history']
        ax.plot([x['epoch'] for x in h], [x['train_mse'] for x in h], color=ORANGE, linewidth=1.6,
                marker='o', markersize=3.5, label='3 seeds' if i == 0 else None)
    ax.set_ylim(0, 0.007)
    ax.set_xlim(0.5, 10.5)
    ax.set_xlabel('Epoch (100 iterations each)')
    ax.set_ylabel('MSE on training crops')
    ax.set_title('(c) Stage 2, error-rate CNN: training loss')
    ax.legend(frameon=False, loc='upper right')
    clean(ax)

    ax = axes[1, 1]
    for i, run in enumerate(runs):
        h = run['history']
        ax.plot([x['epoch'] for x in h], [x['MAE'] for x in h], color=ORANGE, linewidth=1.6, marker='o',
                markersize=3.5, label='error-rate CNN, 3 seeds' if i == 0 else None)
    ax.axhline(runs[0]['confidence_baseline']['MAE'], color=BLUE, linewidth=1.8, label='confidence baseline')
    ax.axhline(runs[0]['constant_MAE'], color=R.COLORS['random'], linewidth=1.4, linestyle=':',
               label='constant (mean training error rate)')
    ax.set_ylim(0.04, 0.08)
    ax.set_xlim(0.5, 10.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MAE of the patch error rate')
    ax.set_title('(d) Stage 2: validation MAE (monitoring only)')
    ax.legend(frameon=False, loc='lower left')
    clean(ax)

    fig.savefig(os.path.join(C.P4_DIR, 'training_curves.png'), dpi=150, bbox_inches='tight', facecolor='#fcfcfb')
    plt.close(fig)


# ---------------------------------------------------------------- one example through the pipeline

def trace(table, tile):
    """Follow the region that the CNN ranks first on one test tile through the three stages."""
    d = table[table.tile == tile].reset_index(drop=True)
    picks = {m: R.select(d, d[m], R.BUDGET) for m in R.RANKINGS}
    i = int(d.cnn_score.values.argmax())
    row = d.iloc[i]
    r, c = int(row.row), int(row.col)
    region = [int(row.r0), int(row.r1), int(row.c0), int(row.c1)]
    prob, pred, gt, valid, err = C.tile_maps(tile)
    image = C.read_image(tile)
    patch = np.s_[r:r + C.PATCH, c:c + C.PATCH]
    uncertainty = 1 - prob.max(axis=0)
    rank = {m: int((d[m] > row[m]).sum()) + 1 for m in R.RANKINGS}

    info = {'tile': tile, 'patch_row_col': [r, c], 'region_r0_r1_c0_c1': region,
            'image_patch_shape': [3, C.PATCH, C.PATCH], 'probability_shape': [C.N_CLASSES, C.PATCH, C.PATCH],
            'cnn_input_shape': [3 + C.N_CLASSES, C.PATCH, C.PATCH],
            'predicted_class_share': {l: float((pred[patch] == k).mean()) for k, l in enumerate(C.LABELS)},
            'true_class_share_scored_px': {l: float((gt[patch][valid[patch]] == k).mean()) for k, l in enumerate(C.LABELS)},
            'confidence_score': float(row.conf_score), 'cnn_score_seed0': float(row.cnn_score),
            'true_error_rate_patch': float(row.err_rate), 'true_error_rate_region': float(row.oracle),
            'regions_in_tile': len(d), 'rank_cnn': rank['cnn_score'], 'rank_confidence': rank['conf_score'],
            'rank_true_error_rate': int((d.oracle > row.oracle).sum()) + 1,
            'selected_by_cnn': bool(i in picks['cnn_score']), 'selected_by_confidence': bool(i in picks['conf_score']),
            'budget': R.BUDGET, 'regions_selected_cnn': int(len(picks['cnn_score'])),
            'region_wrong_px': int(row.region_err), 'region_scored_px': int(row.region_valid),
            'tile_wrong_px': int(row.tile_err),
            'tile_coverage_cnn': float(d.region_err.values[picks['cnn_score']].sum() / row.tile_err),
            'tile_coverage_confidence': float(d.region_err.values[picks['conf_score']].sum() / row.tile_err)}

    plt.rcParams.update(R.BIG)
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 4.1), constrained_layout=True,
                             gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.02 * image.shape[1] / image.shape[0] + 0.12]})
    axes[0].imshow(image[patch])
    R.bare(axes[0], 'Input patch, tile {}\n3×256×256'.format(tile))
    axes[1].imshow(U.convert_to_color(pred)[patch])
    R.bare(axes[1], '① Class map\n(argmax of 6×256×256)')
    im = axes[2].imshow(uncertainty[patch], cmap=R.BLUES, vmin=0, vmax=0.6)
    R.bare(axes[2], '① 1 − max probability\npatch mean {:.3f}'.format(row.conf_score))
    fig.colorbar(im, ax=axes[2], orientation='horizontal', fraction=0.045, pad=0.03, aspect=28)
    axes[3].imshow(R.gray(image[patch]), cmap='gray', vmin=0, vmax=255)
    axes[3].imshow(R.error_overlay(err[patch]))
    R.bare(axes[3], 'Wrong pixels (scoring only)\ntrue error rate {:.3f}'.format(row.err_rate))
    heat = np.full(err.shape, np.nan)
    for r0, r1, c0, c1, v in zip(d.r0, d.r1, d.c0, d.c1, d.cnn_score):
        heat[r0:r1, c0:c1] = v
    im = axes[4].imshow(heat, cmap=R.BLUES, vmin=0, vmax=float(np.ceil(d.cnn_score.max() * 20) / 20))
    R.outline(axes[4], d, picks['cnn_score'], 'cnn_score')
    r0, r1, c0, c1 = region
    axes[4].add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=INK, linewidth=3))
    R.bare(axes[4], '② CNN score {:.3f}\n③ rank {} of {}: selected'.format(
        row.cnn_score, rank['cnn_score'], len(d)))
    fig.colorbar(im, ax=axes[4], orientation='horizontal', fraction=0.045, pad=0.03, aspect=28)
    classes = [Patch(facecolor=np.array(U.palette[k]) / 255, edgecolor=MUTED, label=C.LABELS[k])
               for k in range(C.N_CLASSES)]
    extra = [Patch(facecolor='none', edgecolor=ORANGE, linewidth=2.2, label='picked by error-CNN ranking'),
             Patch(facecolor='none', edgecolor=INK, linewidth=3, label='traced region')]
    fig.legend(handles=classes + extra, loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(os.path.join(C.P4_DIR, 'trace_tile{}.png'.format(tile)), dpi=150, bbox_inches='tight',
                facecolor='#fcfcfb')
    plt.close(fig)
    with open(os.path.join(C.P4_DIR, 'trace.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return info


# ---------------------------------------------------------------- scores against the true error rate

def score_scatter(table):
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True, sharey=True)
    panels = [('conf_score', BLUE, 'Confidence score: mean (1 − max probability)'),
              ('cnn_score', ORANGE, 'Error rate predicted by the CNN (seed 0)')]
    for ax, (column, color, label) in zip(axes, panels):
        ax.plot([0, 0.9], [0, 0.9], color=MUTED, linewidth=0.8, linestyle=':')
        ax.text(0.405, 0.435, 'score = true rate', color=MUTED, fontsize=8, rotation=28, ha='right', va='bottom')
        ax.scatter(table[column], table.err_rate, s=20, color=color, alpha=0.65, edgecolors='white', linewidths=0.5)
        rho = table[column].corr(table.err_rate, method='spearman')
        ax.text(0.97, 0.05, 'Spearman ρ = {:.2f}\nlargest score {:.2f}\n{} patches'.format(rho, table[column].max(), len(table)),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color=INK)
        ax.set_xlim(0, 0.45)
        ax.set_ylim(0, 0.9)
        ax.set_xlabel(label)
        clean(ax)
    axes[0].set_ylabel('True error rate of the patch')
    fig.suptitle('Test tiles: review score against the true error rate, one point per patch', fontsize=11)
    fig.savefig(os.path.join(C.P4_DIR, 'score_scatter.png'), dpi=150, bbox_inches='tight', facecolor='#fcfcfb')
    plt.close(fig)


# ---------------------------------------------------------------- where the errors are

def auroc(pos_hist, neg_hist):
    """Probability that a positive scores higher than a negative, from histograms over the same bins."""
    below = np.cumsum(neg_hist) - neg_hist
    return float(((below + 0.5 * neg_hist) * pos_hist).sum() / (pos_hist.sum() * neg_hist.sum()))


def analyse(phase):
    """Pixel-level and region-level description of the segmentation errors on the evaluation tiles."""
    tiles, table, seeds, _ = R.load_tables(phase)
    bins = 1000
    wrong_hist, right_hist = np.zeros(bins), np.zeros(bins)
    pairs = np.zeros((C.N_CLASSES, C.N_CLASSES), np.int64)
    confident_wrong = {}          # (tile, r0, c0) -> wrong pixels with max probability >= CONFIDENT
    for tile in tiles:
        prob, pred, gt, valid, err = C.tile_maps(tile)
        max_prob = prob.max(axis=0)
        level = np.minimum((np.clip(1 - max_prob, 0, 1) * bins).astype(np.int64), bins - 1)   # uncertainty bin
        wrong_hist += np.bincount(level[err], minlength=bins)
        right_hist += np.bincount(level[valid & ~err], minlength=bins)
        pairs += np.bincount(C.N_CLASSES * gt[err].astype(np.int64) + pred[err],
                             minlength=C.N_CLASSES ** 2).reshape(C.N_CLASSES, C.N_CLASSES)
        sure = err & (max_prob >= CONFIDENT)
        for r0, r1, c0, c1 in table.loc[table.tile == tile, ['r0', 'r1', 'c0', 'c1']].values:
            confident_wrong[(tile, r0, c0)] = int(sure[r0:r1, c0:c1].sum())
    table['confident_wrong'] = [confident_wrong[(t, r0, c0)] for t, r0, c0 in zip(table.tile, table.r0, table.c0)]

    n_wrong, n_right = wrong_hist.sum(), right_hist.sum()
    centers = 1 - (np.arange(bins) + 0.5) / bins      # max probability at the bin centre
    cut = bins - int(round(CONFIDENT * bins))          # uncertainty bins below this have max prob >= CONFIDENT
    order = np.argsort(pairs.ravel())[::-1][:5]
    out = {'subset': C.EVAL_SUBSET[phase], 'tiles': tiles,
           'pixels': {'scored': int(n_wrong + n_right), 'wrong': int(n_wrong),
                      'error_rate': float(n_wrong / (n_wrong + n_right)),
                      'mean_max_prob_wrong': float((centers * wrong_hist).sum() / n_wrong),
                      'mean_max_prob_right': float((centers * right_hist).sum() / n_right),
                      'share_of_wrong_px_with_max_prob_ge_{}'.format(CONFIDENT): float(wrong_hist[:cut].sum() / n_wrong),
                      'share_of_right_px_with_max_prob_ge_{}'.format(CONFIDENT): float(right_hist[:cut].sum() / n_right),
                      'pixel_auroc_uncertainty_detects_errors': auroc(wrong_hist, right_hist)},
           'top_confusions_truth_to_predicted': [
               {'truth': C.LABELS[k // C.N_CLASSES], 'predicted': C.LABELS[k % C.N_CLASSES],
                'share_of_wrong_px': float(pairs.ravel()[k] / n_wrong)} for k in order]}

    # regions: how concentrated the errors are and what each ranking picks
    picked = {m: np.zeros(len(table), bool) for m in R.RANKINGS + ['oracle']}
    for tile, d in table.groupby('tile', sort=False):
        for m in picked:
            picked[m][d.index[R.select(d, d[m], R.BUDGET)]] = True
    high = (table.oracle >= 0.3).values
    total_err = table.region_err.sum()
    out['regions'] = {
        'count': len(table),
        'true_error_rate': {'mean': float(table.oracle.mean()), 'median': float(table.oracle.median()),
                            'max': float(table.oracle.max())},
        'score_max': {'confidence': float(table.conf_score.max()),
                      'cnn_per_seed': [float(s.cnn_score.max()) for s in seeds]},
        'score_mean': {'confidence': float(table.conf_score.mean()),
                       'cnn_per_seed': [float(s.cnn_score.mean()) for s in seeds]},
        'high_error_regions_ge_0.3': {
            'count': int(high.sum()), 'share_of_wrong_px': float(table.region_err[high].sum() / total_err),
            'picked_by_confidence': int((high & picked['conf_score']).sum()),
            'picked_by_cnn_seed0': int((high & picked['cnn_score']).sum()),
            'picked_by_true_error_rate': int((high & picked['oracle']).sum())},
        'picked_by_both_rankings': int((picked['conf_score'] & picked['cnn_score']).sum()),
        'picked_by_confidence': int(picked['conf_score'].sum()), 'picked_by_cnn_seed0': int(picked['cnn_score'].sum())}
    # confidently wrong pixels inside / outside the regions the confidence ranking sends to review
    inside, outside = picked['conf_score'], ~picked['conf_score']
    out['confidently_wrong'] = {
        'threshold': CONFIDENT,
        'share_among_wrong_px_in_regions_picked_by_confidence':
            float(table.confident_wrong[inside].sum() / table.region_err[inside].sum()),
        'share_among_wrong_px_in_regions_not_picked':
            float(table.confident_wrong[outside].sum() / table.region_err[outside].sum()),
        # the regions the oracle reviews but the confidence ranking does not
        'regions_oracle_picks_but_confidence_misses': int((picked['oracle'] & outside).sum()),
        'share_confidently_wrong_in_those_regions': float(
            table.confident_wrong[picked['oracle'] & outside].sum()
            / max(table.region_err[picked['oracle'] & outside].sum(), 1))}
    return out, table


def main():
    os.makedirs(C.P4_DIR, exist_ok=True)
    print('P4: drawing the training curves')
    training_curves()
    result = {}
    for phase in ('dev', 'test'):
        print('P4: analysing the segmentation errors of the {} tiles'.format(C.EVAL_SUBSET[phase]))
        result[C.EVAL_SUBSET[phase]], table = analyse(phase)
    with open(os.path.join(C.P4_DIR, 'analysis.json'), 'w') as f:
        json.dump(result, f, indent=1)
    print('P4: drawing the score scatter and the traced example (test tiles)')
    score_scatter(table)
    info = trace(table, C.load_split()['test'][0])
    print('  traced tile {} patch {}: confidence {:.3f}, CNN {:.3f}, true {:.3f}, CNN rank {} of {}'.format(
        info['tile'], info['patch_row_col'], info['confidence_score'], info['cnn_score_seed0'],
        info['true_error_rate_patch'], info['rank_cnn'], info['regions_in_tile']))


if __name__ == '__main__':
    main()
