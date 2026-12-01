"""P4 - pipeline flowchart -> outputs/p4/pipeline.png

    python -m P4_review.flowchart
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import g09_common as C

plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'axes.unicode_minus': False})
INK, MUTED, EDGE = '#0b0b0b', '#52514e', '#8a8983'
FILL = {'data': '#f0efec', 'net': '#cde2fb', 'step': '#fde3d6', 'target': '#fcfcfb'}


def box(ax, x, y, w, h, title, body='', kind='data', dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', facecolor=FILL[kind],
                                edgecolor=EDGE, linewidth=1.1, linestyle='--' if dashed else '-'))
    ax.text(x + w / 2, y + h - 0.16, title, ha='center', va='top', fontsize=10.5, fontweight='bold', color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.54, body, ha='center', va='top', fontsize=8.8, color=MUTED, linespacing=1.45)


def arrow(ax, start, end, label='', dashed=False, label_offset=(0, 0.12), rad=0.0, bold=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=13, color=INK if bold else MUTED,
                                 linewidth=2.0 if bold else 1.2, linestyle='--' if dashed else '-',
                                 connectionstyle='arc3,rad={}'.format(rad), shrinkA=2, shrinkB=2))
    if label:
        ax.text((start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1], label,
                ha='center', va='bottom', fontsize=8.8, color=INK, fontweight='bold' if bold else 'normal',
                linespacing=1.3)


def main():
    split = C.load_split()
    fig, ax = plt.subplots(figsize=(12.6, 5.55))
    fig.patch.set_facecolor('#fcfcfb')
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.6)
    ax.axis('off')

    # main row: data -> (1) -> (2) -> (3) -> map
    box(ax, 0.15, 2.7, 2.1, 1.5, 'Aerial tile', 'NIR / red / green\n256×256 patches')
    box(ax, 2.65, 2.7, 3.3, 1.5, '① UNetFormer segmentation', 'neural stage 1\nsix class probabilities per pixel', 'net')
    box(ax, 7.2, 2.7, 2.8, 1.5, '② Error-rate CNN', 'neural stage 2 (ResNet-50)\none number in [0, 1] per patch', 'net')
    box(ax, 11.15, 2.7, 3.2, 1.5, '③ Review-region selection', 'scores placed back on the tile,\n'
        'top regions picked up to the budget', 'step')
    box(ax, 10.9, 0.35, 3.7, 1.2, 'Review map with marked regions', 'error coverage = wrong pixels in the\n'
        'regions ÷ wrong pixels in the tile')
    arrow(ax, (2.25, 3.45), (2.65, 3.45))
    arrow(ax, (5.95, 3.3), (7.2, 3.3), 'class\nprobabilities\n6×256×256', bold=True, label_offset=(0, 0.1))
    arrow(ax, (10.0, 3.3), (11.15, 3.3), 'patch\nerror-rate\nscore', bold=True, label_offset=(0, 0.1))
    arrow(ax, (12.75, 2.7), (12.75, 1.55))
    # the image is also an input of (2)
    box(ax, 3.75, 1.75, 3.2, 0.5, '', '', 'data')
    ax.text(5.35, 2.0, 'image of the same patch (3 channels)', ha='center', va='center', fontsize=8.8, color=MUTED)
    arrow(ax, (6.7, 2.25), (7.5, 2.7))
    # the confidence baseline reads the same probability maps and feeds (3) directly
    box(ax, 6.85, 0.35, 3.5, 1.2, 'Confidence baseline (control)', 'mean of (1 − max class probability)\n'
        'over the scored pixels of the patch', 'step', dashed=True)
    ax.plot([3.3, 3.3, 6.35], [2.68, 0.95, 0.95], color=MUTED, linewidth=1.2, linestyle='--')
    arrow(ax, (6.25, 0.95), (6.85, 0.95), dashed=True)
    ax.text(4.85, 1.02, 'class probabilities', ha='center', va='bottom', fontsize=8.8, color=INK)
    arrow(ax, (10.35, 0.95), (11.6, 2.7), dashed=True, rad=0.15)
    ax.text(10.9, 2.05, 'baseline score', ha='right', va='bottom', fontsize=8.8, color=INK)

    # training targets
    box(ax, 2.5, 4.95, 3.6, 1.45, 'Training target ①', 'pixel-wise cross-entropy;\ntarget = six-class ground truth\n'
        'training tiles: {}'.format(' '.join(split['seg_train'])), 'target')
    box(ax, 6.7, 4.95, 3.8, 1.45, 'Training target ②', 'MSE; target = true error rate of the patch\n'
        '= wrong scored pixels ÷ scored pixels\ntraining tiles: {} (not seen by ①)'.format(
            ' '.join(split['err_train'])), 'target')
    arrow(ax, (4.3, 4.95), (4.3, 4.2))
    arrow(ax, (8.6, 4.95), (8.6, 4.2))
    box(ax, 10.7, 4.95, 4.1, 1.45, 'Evaluation', 'validation tiles: {} (development)\ntest tiles: {} (held out,\n'
        'scored once after all settings were frozen)'.format(' '.join(split['val']), ' '.join(split['test'])), 'target')
    arrow(ax, (12.75, 4.95), (12.75, 4.2))

    os.makedirs(C.P4_DIR, exist_ok=True)
    fig.savefig(os.path.join(C.P4_DIR, 'pipeline.png'), dpi=150, bbox_inches='tight')
    print('P4: drew the pipeline flowchart')


if __name__ == '__main__':
    main()
