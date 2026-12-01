"""P3 - train the error-rate CNN, or score the held-out test tiles with the trained CNNs.

    python -m P3_error.train_cnn           train on the err_train tiles, score the validation tiles
    python -m P3_error.train_cnn --test    load the saved weights (no training), score the test tiles

Input : a 256x256 patch as 9 channels = image (NIR, R, G) + the six class probabilities of P2.
Target: the patch's true error rate from P3 (wrong scored pixels / scored pixels).
The training tiles were not seen by the segmentation model, so the CNN learns the errors
that model makes on new imagery. The schedule is fixed and the last weights are used:
nothing is selected on the evaluation tiles.
Training: one CNN per seed is trained on the err_train tiles and scores the validation tiles;
one more is trained on one err_train tile and scores the other (check inside the training tiles).
Each run writes outputs/p3/error_cnn_<name>.pth, cnn_scores_<name>.csv (patch table +
cnn_score) and cnn_metrics_<name>.json. With --test the files end in _test.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import g09_common as C
from model.ResNet import ResNetRegressor

SEEDS = [0, 1, 2]
EPOCHS = 10
ITERS_PER_EPOCH = 100
BATCH_SIZE = 32
LR = 1e-4

_TILES = {}


def tile_tensors(tile):
    """CNN input of a whole tile (9, H, W), scored-pixel mask and error mask, kept on the GPU."""
    if tile not in _TILES:
        prob, _, _, valid, err = C.tile_maps(tile)
        image = C.read_image(tile).transpose(2, 0, 1).astype(np.float32) / 255
        _TILES[tile] = (torch.from_numpy(np.concatenate([image, prob])).cuda(),
                        torch.from_numpy(valid).cuda().float(), torch.from_numpy(err).cuda().float())
    return _TILES[tile]


class RandomPatches:
    """Random 256x256 crops (any position, random flips / 90-degree rotations) of the training tiles."""

    def __init__(self, tiles):
        self.tiles = [tile_tensors(t) for t in tiles]
        positions = [(x.shape[1] - C.PATCH + 1) * (x.shape[2] - C.PATCH + 1) for x, _, _ in self.tiles]
        self.weights = [p / sum(positions) for p in positions]

    def batch(self, n):
        xs, ys = [], []
        while len(xs) < n:
            x, valid, err = random.choices(self.tiles, self.weights)[0]
            r = random.randint(0, x.shape[1] - C.PATCH)
            c = random.randint(0, x.shape[2] - C.PATCH)
            n_valid = valid[r:r + C.PATCH, c:c + C.PATCH].sum()
            if n_valid == 0:        # no scored pixel -> no label
                continue
            patch = x[:, r:r + C.PATCH, c:c + C.PATCH]
            if random.random() < 0.5:
                patch = patch.flip(2)
            xs.append(torch.rot90(patch, random.randint(0, 3), (1, 2)))
            ys.append(err[r:r + C.PATCH, c:c + C.PATCH].sum() / n_valid)
        return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def score_patches(net, table):
    """CNN output for every row of the patch table (same order)."""
    net.eval()
    scores = np.zeros(len(table))
    for tile, rows in table.groupby('tile', sort=False):
        x = tile_tensors(tile)[0]
        patches = torch.stack([x[:, r:r + C.PATCH, c:c + C.PATCH] for r, c in zip(rows.row, rows.col)])
        scores[table.index.get_indexer(rows.index)] = torch.cat(
            [net(b) for b in patches.split(64)]).cpu().numpy()
    return scores


def evaluate(scores, table):
    return {'MAE': float(np.abs(scores - table.err_rate).mean()),
            'spearman': float(pd.Series(scores).corr(table.err_rate.reset_index(drop=True), method='spearman'))}


def summary(eval_table, train_table):
    """Error-rate metrics of the CNN, the confidence baseline and a constant prediction."""
    return {'n_eval_patches': len(eval_table), 'eval_mean_err_rate': float(eval_table.err_rate.mean()),
            'cnn': evaluate(eval_table.cnn_score.values, eval_table),
            'confidence_baseline': evaluate(eval_table.conf_score.values, eval_table),
            # predicting the mean error rate of the training patches for every patch
            'constant_MAE': float(np.abs(train_table.err_rate.mean() - eval_table.err_rate).mean())}


def run(name, train_tiles, eval_tiles, seed):
    print('P3: training the error-rate CNN "{}" on tiles {}, scoring tiles {}'.format(name, train_tiles, eval_tiles))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    table = pd.read_csv(C.patch_table('dev'), dtype={'tile': str})
    eval_table = table[table.tile.isin(eval_tiles)].reset_index(drop=True)
    train_table = table[table.tile.isin(train_tiles)]
    data = RandomPatches(train_tiles)
    net = ResNetRegressor(in_chans=9).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * ITERS_PER_EPOCH)

    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        losses = []
        for _ in range(ITERS_PER_EPOCH):
            x, y = data.batch(BATCH_SIZE)
            loss = F.mse_loss(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        # monitoring only: the schedule is fixed, no checkpoint is picked from these numbers
        m = evaluate(score_patches(net, eval_table), eval_table)
        history.append(dict(m, epoch=epoch, train_mse=float(np.mean(losses))))
        print('  epoch {:2d}/{}  train MSE {:.5f}  eval MAE {:.4f}  Spearman {:.3f}'.format(
            epoch, EPOCHS, np.mean(losses), m['MAE'], m['spearman']))

    torch.save(net.state_dict(), C.cnn_weights_file(name))
    eval_table['cnn_score'] = score_patches(net, eval_table)
    eval_table.to_csv(os.path.join(C.P3_DIR, 'cnn_scores_{}.csv'.format(name)), index=False)
    result = {'args': {'model': C.SEG_MODEL, 'epochs': EPOCHS, 'iters_per_epoch': ITERS_PER_EPOCH,
                       'batch_size': BATCH_SIZE, 'lr': LR, 'seed': seed},
              'train_tiles': train_tiles, 'eval_tiles': eval_tiles}
    result.update(summary(eval_table, train_table), history=history)
    with open(os.path.join(C.P3_DIR, 'cnn_metrics_{}.json'.format(name)), 'w') as f:
        json.dump(result, f, indent=1)


def score_test(seed):
    """Final evaluation: score the test patches with the saved weights of one seed. No training."""
    name = 'seed{}'.format(seed)
    split = C.load_split()
    print('P3: scoring the test tiles {} with the saved error-rate CNN "{}"'.format(split['test'], name))
    eval_table = pd.read_csv(C.patch_table('test'), dtype={'tile': str})
    assert set(eval_table.tile) == set(split['test'])
    dev = pd.read_csv(C.patch_table('dev'), dtype={'tile': str})
    net = ResNetRegressor(in_chans=9, pretrained=False).cuda()
    net.load_state_dict(torch.load(C.cnn_weights_file(name), map_location='cuda'))
    eval_table['cnn_score'] = score_patches(net, eval_table)
    eval_table.to_csv(os.path.join(C.P3_DIR, 'cnn_scores_{}_test.csv'.format(name)), index=False)
    result = {'weights': os.path.relpath(C.cnn_weights_file(name), C.ROOT).replace(os.sep, '/'), 'seed': seed,
              'train_tiles': split['err_train'], 'eval_tiles': split['test']}
    result.update(summary(eval_table, dev[dev.tile.isin(split['err_train'])]))
    with open(os.path.join(C.P3_DIR, 'cnn_metrics_{}_test.json'.format(name)), 'w') as f:
        json.dump(result, f, indent=1)
    print('  CNN MAE {:.4f} (Spearman {:.3f}) | confidence baseline MAE {:.4f} (Spearman {:.3f})'.format(
        result['cnn']['MAE'], result['cnn']['spearman'], result['confidence_baseline']['MAE'],
        result['confidence_baseline']['spearman']))


def main(phase='dev'):
    if phase == 'test':
        for seed in SEEDS:
            score_test(seed)
        return
    split = C.load_split()
    for seed in SEEDS:
        run('seed{}'.format(seed), split['err_train'], split['val'], seed)
    # check inside the training tiles: train on one err_train tile, score the other
    assert split['err_train'] == ['17', '28']
    run('cv_e10_eval17', train_tiles=['28'], eval_tiles=['17'], seed=0)


if __name__ == '__main__':
    main(C.phase_from_cli(__doc__.split('\n')[0]))
