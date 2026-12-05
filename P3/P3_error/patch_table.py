import os

import numpy as np
import pandas as pd

import g09_common as C


def patch_rows(tile, subset):
    prob, _, _, valid, err = C.tile_maps(tile)
    uncertainty = 1 - prob.max(axis=0)
    tile_valid, tile_err = int(valid.sum()), int(err.sum())
    rows = []
    for r, c, r0, r1, c0, c1 in C.grid(*valid.shape):
        patch = np.s_[r:r + C.PATCH, c:c + C.PATCH]
        if not valid[patch].any():
            continue
        n_valid, n_err = int(valid[patch].sum()), int(err[patch].sum())
        rows.append({'subset': subset, 'tile': tile, 'row': r, 'col': c, 'n_valid': n_valid, 'n_err': n_err,
                     'err_rate': n_err / n_valid,
                     'conf_score': float(uncertainty[patch][valid[patch]].mean()),
                     'conf_all': float(uncertainty[patch].mean()),
                     'r0': r0, 'r1': r1, 'c0': c0, 'c1': c1,
                     'region_valid': int(valid[r0:r1, c0:c1].sum()), 'region_err': int(err[r0:r1, c0:c1].sum()),
                     'tile_valid': tile_valid, 'tile_err': tile_err})
    return rows


def main(phase='dev'):
    subsets = C.PHASES[phase]
    os.makedirs(C.P3_DIR, exist_ok=True)
    split = C.load_split()
    rows = [row for subset in subsets for tile in split[subset] for row in patch_rows(tile, subset)]
    pd.DataFrame(rows).to_csv(C.patch_table(phase), index=False)


if __name__ == '__main__':
    main(C.phase_from_cli('P3 - confidence baseline and true error rate of every patch.'))
