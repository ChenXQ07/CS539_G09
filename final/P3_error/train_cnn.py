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
    if tile not in _TILES:
        prob, _, _, valid, err = C.tile_maps(tile)
        image = C.read_image(tile).transpose(2, 0, 1).astype(np.float32) / 255
        _TILES[tile] = (torch.from_numpy(np.concatenate([image, prob])).cuda(),
                        torch.from_numpy(valid).cuda().float(), torch.from_numpy(err).cuda().float())
    return _TILES[tile]


class RandomPatches:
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
            if n_valid == 0:
                continue
            patch = x[:, r:r + C.PATCH, c:c + C.PATCH]
            if random.random() < 0.5:
                patch = patch.flip(2)
            xs.append(torch.rot90(patch, random.randint(0, 3), (1, 2)))
            ys.append(err[r:r + C.PATCH, c:c + C.PATCH].sum() / n_valid)
        return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def score_patches(net, table):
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
    return {'n_eval_patches': len(eval_table), 'eval_mean_err_rate': float(eval_table.err_rate.mean()),
            'cnn': evaluate(eval_table.cnn_score.values, eval_table),
            'confidence_baseline': evaluate(eval_table.conf_score.values, eval_table),
            'constant_MAE': float(np.abs(train_table.err_rate.mean() - eval_table.err_rate).mean())}


def run(name, train_tiles, eval_tiles, seed):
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
    name = 'seed{}'.format(seed)
    split = C.load_split()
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


def main(phase='dev'):
    if phase == 'test':
        for seed in SEEDS:
            score_test(seed)
        return
    split = C.load_split()
    for seed in SEEDS:
        run('seed{}'.format(seed), split['err_train'], split['val'], seed)
    assert split['err_train'] == ['17', '28']
    run('cv_e10_eval17', train_tiles=['28'], eval_tiles=['17'], seed=0)


if __name__ == '__main__':
    main(C.phase_from_cli('P3 - train the error-rate CNN, or score the held-out test tiles with the trained CNNs.'))
