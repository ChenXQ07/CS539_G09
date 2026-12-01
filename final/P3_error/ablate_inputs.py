"""P3 - which of its two inputs does the trained error-rate CNN rely on? (analysis, no training)

    python -m P3_error.ablate_inputs           validation tiles
    python -m P3_error.ablate_inputs --test    held-out test tiles

The saved CNNs score every patch three times:
    full       image + class probabilities, as in the pipeline
    no_image   every image channel replaced by its mean over the patch (no spatial image content)
    no_prob    every probability channel replaced by 1/6 (no information from the segmentation model)
For each variant it reports MAE and Spearman correlation with the true error rate and the pooled
error coverage at the review budget of P4, per seed and averaged. Nothing is selected from these
numbers. Writes outputs/p3/input_ablation[_test].json.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

import g09_common as C
from model.ResNet import ResNetRegressor
from P3_error import train_cnn as T
from P4_review import run as R


def ablate(x, variant):
    """x: (N, 9, 256, 256) = image (3) + class probabilities (6)."""
    x = x.clone()
    if variant == 'no_image':
        x[:, :3] = x[:, :3].mean(dim=(2, 3), keepdim=True)
    elif variant == 'no_prob':
        x[:, 3:] = 1 / C.N_CLASSES
    return x


@torch.no_grad()
def score(net, table, variant):
    net.eval()
    out = np.zeros(len(table))
    for tile, rows in table.groupby('tile', sort=False):
        x = T.tile_tensors(tile)[0]
        patches = torch.stack([x[:, r:r + C.PATCH, c:c + C.PATCH] for r, c in zip(rows.row, rows.col)])
        out[table.index.get_indexer(rows.index)] = torch.cat(
            [net(ablate(b, variant)) for b in patches.split(64)]).cpu().numpy()
    return out


def main(phase='dev'):
    subset = C.EVAL_SUBSET[phase]
    tiles = C.load_split()[subset]
    print('P3: input ablation of the saved error-rate CNNs on the {} tiles'.format(subset))
    table = pd.read_csv(C.patch_table(phase), dtype={'tile': str})
    table = table[table.tile.isin(tiles)].reset_index(drop=True)
    result = {'subset': subset, 'tiles': tiles, 'budget': R.BUDGET, 'per_seed': {}, 'mean': {}}
    for seed in T.SEEDS:
        net = ResNetRegressor(in_chans=9, pretrained=False).cuda()
        net.load_state_dict(torch.load(C.cnn_weights_file('seed{}'.format(seed)), map_location='cuda'))
        result['per_seed'][seed] = {}
        for variant in ('full', 'no_image', 'no_prob'):
            scored = table.assign(cnn_score=score(net, table, variant))
            m = T.evaluate(scored.cnn_score.values, scored)
            m['coverage'] = R.compare(scored, {'cnn_score': 'cnn_score'}, R.BUDGET)['cnn_score']['all']['coverage']
            m['max_score'] = float(scored.cnn_score.max())
            result['per_seed'][seed][variant] = m
    for variant in ('full', 'no_image', 'no_prob'):
        result['mean'][variant] = {k: float(np.mean([result['per_seed'][s][variant][k] for s in T.SEEDS]))
                                   for k in ('MAE', 'spearman', 'coverage', 'max_score')}
        print('  {:8s} MAE {MAE:.4f}  Spearman {spearman:.3f}  coverage {coverage:.3f}'.format(
            variant, **result['mean'][variant]))
    with open(os.path.join(C.P3_DIR, 'input_ablation{}.json'.format(C.tag(phase))), 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main(C.phase_from_cli(__doc__.split('\n')[0]))
