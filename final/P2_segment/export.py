"""P2 - score the trained segmentation models and export the result of C.SEG_MODEL.

    python -m P2_segment.export           development tiles (err_train and validation)
    python -m P2_segment.export --test    held-out test tiles (final evaluation)

For every model whose weights are present it writes outputs/p2/metrics_<model>[_test].json
(per-class IoU, mIoU and overall accuracy per subset and per tile). For C.SEG_MODEL it also
saves, per tile, under outputs/p2/export/<model>/:
    tile<id>_prob.npy        six-channel class probabilities, float16, (6, H, W)
    tile<id>_pred.png        predicted class per pixel (0..5)
    tile<id>_pred_color.png  the same in the ISPRS colours
    tile<id>_meta.json       tile id, size and the coordinates of its 256x256 patches
"""
import json
import os

import numpy as np
import torch
from skimage import io

import g09_common as C
import train as T
import utils as U

MODELS = ['UNetformer', 'ResNet', 'ViT']
STRIDE = 32                      # step of the sliding 256x256 window


@torch.no_grad()
def predict_tile(net, tile, batch_size=32):
    """Sliding 256x256 windows; overlapping logits are averaged (same prediction as train.test)."""
    img = torch.from_numpy((C.read_image(tile) / 255.0).astype('float32').transpose(2, 0, 1)).cuda()
    shape = tuple(img.shape[1:])
    logits = torch.zeros((C.N_CLASSES,) + shape, device='cuda')
    count = torch.zeros(shape, device='cuda')
    windows = U.sliding_window(np.empty(shape), step=STRIDE, window_size=U.WINDOW_SIZE)
    for coords in U.grouper(batch_size, windows):
        out = net(torch.stack([img[:, x:x + w, y:y + h] for x, y, w, h in coords])).float()
        for o, (x, y, w, h) in zip(out, coords):
            logits[:, x:x + w, y:y + h] += o
            count[x:x + w, y:y + h] += 1
    prob = torch.softmax(logits / count, dim=0)
    return prob.cpu().numpy(), prob.argmax(dim=0).cpu().numpy().astype(np.uint8)


def confusion(pred, gt):
    valid = gt != C.IGNORE
    return np.bincount(C.N_CLASSES * gt[valid].astype(np.int64) + pred[valid],
                       minlength=C.N_CLASSES ** 2).reshape(C.N_CLASSES, C.N_CLASSES)


def scores(cm):
    with np.errstate(invalid='ignore'):   # a class absent from both maps has no IoU (nan)
        iou = np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm))
        f1 = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))
    return {'IoU': dict(zip(C.LABELS, [float(v) for v in iou])),
            'mIoU': float(np.nanmean(iou[:5])),          # project convention: clutter excluded
            'mIoU_6class': float(np.nanmean(iou)),
            'mF1': float(np.nanmean(f1[:5])),
            'OA': float(np.diag(cm).sum() / cm.sum()),
            'error_rate': float(1 - np.diag(cm).sum() / cm.sum()),
            'confusion': cm.tolist()}             # rows: ground truth, columns: prediction


def save_tile(tile, subset, prob, pred):
    files = C.export_files(tile)
    os.makedirs(os.path.dirname(files['prob']), exist_ok=True)
    np.save(files['prob'], prob.astype(np.float16))
    io.imsave(files['pred'], pred, check_contrast=False)
    io.imsave(files['color'], U.convert_to_color(pred), check_contrast=False)
    with open(files['meta'], 'w') as f:
        json.dump({'tile': tile, 'subset': subset, 'height': pred.shape[0], 'width': pred.shape[1],
                   'patch': C.PATCH, 'patches_row_col_r0_r1_c0_c1': C.grid(*pred.shape)}, f)


def main(phase='dev'):
    split = C.load_split()
    subsets = C.PHASES[phase]
    for model in MODELS:
        weights = C.weights_file(model)
        if not os.path.isfile(weights):
            assert model != C.SEG_MODEL, 'missing weights of the pipeline model: ' + weights
            print('P2: no weights for {} ({}), skipped'.format(model, os.path.relpath(weights, C.ROOT)))
            continue
        print('P2: predicting the {} tiles with {}'.format(' and '.join(subsets), model))
        net = T.build_model(model).cuda()
        net.load_state_dict(torch.load(weights, map_location='cuda'))
        net.eval()

        result = {'model': model, 'weights': os.path.relpath(weights, C.ROOT).replace(os.sep, '/'),
                  'stride': STRIDE}
        for subset in subsets:
            total, per_tile = np.zeros((C.N_CLASSES, C.N_CLASSES), np.int64), {}
            for tile in split[subset]:
                prob, pred = predict_tile(net, tile)
                cm = confusion(pred, C.read_gt(tile))
                total += cm
                per_tile[tile] = scores(cm)
                if model == C.SEG_MODEL:
                    save_tile(tile, subset, prob, pred)
            result[subset] = dict(scores(total), tiles=split[subset], per_tile=per_tile)
            print('  {} {}: mIoU {:.4f}  OA {:.4f}'.format(subset, split[subset], result[subset]['mIoU'],
                                                         result[subset]['OA']))
        with open(os.path.join(C.P2_DIR, 'metrics_{}{}.json'.format(model, C.tag(phase))), 'w') as f:
            json.dump(result, f, indent=1)
        del net
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main(C.phase_from_cli(__doc__.split('\n')[0]))
