"""P4 - collect every reported number from the saved outputs of P1-P4 into outputs/results.md.

    python -m P4_review.report
"""
import csv
import glob
import json
import os

import numpy as np

import g09_common as C

MODELS = [('UNetformer', 'UNetFormer (pipeline)'), ('ResNet', 'ResNet-50 U-Net'), ('ViT', 'ViT-B/16 FPN')]


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def pct(x):
    return '{:.1f}%'.format(100 * x)


def mean_range(values, digits):
    return '{0:.{d}f} ({1:.{d}f}-{2:.{d}f})'.format(np.mean(values), min(values), max(values), d=digits)


def segmentation():
    with open(os.path.join(C.P2_DIR, 'weights', 'summary.csv'), encoding='utf-8') as f:
        params = {row['model']: row['params_M'] for row in csv.DictReader(f)}
    lines = ['| Model | Params (M) | Best epoch (selected on validation) | Validation mIoU | Validation OA | '
             'Test mIoU | Test mF1 | Test OA |', '|---|---|---|---|---|---|---|---|']
    classes = ['| Model | ' + ' | '.join(C.LABELS) + ' |', '|---|' + '---|' * C.N_CLASSES]
    for key, name in MODELS:
        history = load(os.path.join(C.P2_DIR, 'weights', '{}_Vaihingen_g09_history.json'.format(key)))['history']
        best = max(history, key=lambda h: h['mIoU'])
        val = load(os.path.join(C.P2_DIR, 'metrics_{}.json'.format(key)))['val']
        test_file = os.path.join(C.P2_DIR, 'metrics_{}_test.json'.format(key))
        test = load(test_file)['test'] if os.path.isfile(test_file) else None
        cells = [params[key], str(best['epoch']), '{:.4f}'.format(val['mIoU']), '{:.4f}'.format(val['OA'])]
        cells += ['{:.4f}'.format(test[k]) for k in ('mIoU', 'mF1', 'OA')] if test else ['-'] * 3
        lines.append('| {} | {} |'.format(name, ' | '.join(cells)))
        if test:
            classes.append('| {} | {} |'.format(name, ' | '.join('{:.3f}'.format(test['IoU'][k]) for k in C.LABELS)))
    return lines + ['', 'Per-class IoU on the test tiles:', ''] + classes


def error_rate():
    out = ['| Method | Validation MAE | Validation Spearman | Test MAE | Test Spearman |', '|---|---|---|---|---|']
    runs = {tag: [load(p) for p in sorted(glob.glob(os.path.join(C.P3_DIR, 'cnn_metrics_seed[0-9]{}.json'.format(tag))))]
            for tag in ('', '_test')}
    cells = {'cnn': [], 'conf': [], 'const': []}
    for tag in ('', '_test'):
        r = runs[tag]
        cells['cnn'] += [mean_range([x['cnn']['MAE'] for x in r], 4), mean_range([x['cnn']['spearman'] for x in r], 3)]
        cells['conf'] += ['{:.4f}'.format(r[0]['confidence_baseline']['MAE']),
                          '{:.3f}'.format(r[0]['confidence_baseline']['spearman'])]
        cells['const'] += ['{:.4f}'.format(r[0]['constant_MAE']), '-']
    out.append('| Error-rate CNN, mean of {} seeds (range) | {} |'.format(len(runs['']), ' | '.join(cells['cnn'])))
    out.append('| Confidence baseline: mean (1 - max probability) | {} |'.format(' | '.join(cells['conf'])))
    out.append('| Constant: mean error rate of the CNN training patches | {} |'.format(' | '.join(cells['const'])))
    out += ['', 'Patches: {} validation (mean true error rate {:.4f}), {} test (mean true error rate {:.4f}).'.format(
        runs[''][0]['n_eval_patches'], runs[''][0]['eval_mean_err_rate'],
        runs['_test'][0]['n_eval_patches'], runs['_test'][0]['eval_mean_err_rate'])]
    return out


def coverage():
    names = [('conf_score', 'Confidence ranking (baseline)'), ('cnn_score', None), ('err_rate', 'True error-rate ranking (upper bound)'),
             ('random', 'Random ranking (expected)')]
    cov = {s: load(os.path.join(C.P4_DIR, s, 'coverage.json')) for s in ('val', 'test')}
    out = ['| Ranking | Validation, pooled | Test, pooled |', '|---|---|---|']
    for key, name in names:
        if key == 'cnn_score':
            out.append('| Error-CNN ranking, mean of {} seeds (range) | {} |'.format(
                len(cov['val']['cnn_seeds']), ' | '.join(
                    '{mean:.1f}% ({min:.1f}-{max:.1f}%)'.format(**cov[s]['cnn_seed_summary']) for s in ('val', 'test'))))
        else:
            out.append('| {} | {} |'.format(name, ' | '.join(pct(cov[s]['results'][key]['all']['coverage']) for s in ('val', 'test'))))
    for subset in ('val', 'test'):
        with open(os.path.join(C.P4_DIR, subset, 'coverage.md'), encoding='utf-8') as f:
            out += ['', 'Per tile, {} (selected area and number of regions in brackets):'.format(
                {'val': 'validation', 'test': 'test'}[subset]), ''] + f.read().strip().split('\n')
    return out


def ablation():
    out = ['| CNN input | Validation Spearman | Validation coverage | Test Spearman | Test coverage |', '|---|---|---|---|---|']
    data = {tag: load(os.path.join(C.P3_DIR, 'input_ablation{}.json'.format(tag)))['mean'] for tag in ('', '_test')}
    names = {'full': 'image + class probabilities (pipeline)', 'no_image': 'image content removed',
             'no_prob': 'class probabilities removed'}
    for key, name in names.items():
        out.append('| {} | {} |'.format(name, ' | '.join(
            '{:.3f} | {}'.format(data[tag][key]['spearman'], pct(data[tag][key]['coverage'])) for tag in ('', '_test'))))
    return out


def main():
    split = C.load_split()
    out = ['# G09 results', '',
           'Generated by `python -m P4_review.report` from the files in `outputs/`. Validation numbers were '
           'available during development; test numbers come from one run made after all settings were frozen.', '',
           '## Data split (by tile, before any patch is cut)', '',
           '| Use | Tiles |', '|---|---|',
           '| Segmentation training | {} |'.format(', '.join(split['seg_train'])),
           '| Error-rate CNN training (not seen by the segmentation model) | {} |'.format(', '.join(split['err_train'])),
           '| Validation (checkpoint selection, development comparisons) | {} |'.format(', '.join(split['val'])),
           '| Test (held out, scored once) | {} |'.format(', '.join(split['test'])),
           '', '## Stage 1: segmentation', '',
           'mIoU and mF1 average the first five classes (clutter excluded); OA covers all scored pixels.', '']
    out += segmentation()
    out += ['', '## Stage 2: patch error-rate prediction', '']
    out += error_rate()
    out += ['', '## Stage 3: error coverage at a 10% review budget', '']
    out += coverage()
    if os.path.isfile(os.path.join(C.P3_DIR, 'input_ablation_test.json')):
        out += ['', '## Input ablation of the error-rate CNN (mean of 3 seeds)', '']
        out += ablation()
    out.append('')
    with open(os.path.join(C.OUT, 'results.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print('P4: wrote outputs/results.md')


if __name__ == '__main__':
    main()
