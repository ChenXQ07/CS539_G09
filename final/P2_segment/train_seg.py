"""P2 - train the segmentation models on the fixed G09 split.

Runs the existing train.py with its default settings (50 epochs, seed 0); only the tiles and
the output folders differ: every model trains on the 8 seg_train tiles and is validated once
per epoch on the 2 validation tiles. The test tiles are not read. Weights, history and
summary.csv go to outputs/p2/weights, logs to outputs/p2/log.
"""
import os

import g09_common as C
import train as T

MODELS = ['UNetformer', 'ResNet', 'ViT']   # trained one after another


def main():
    split = C.load_split()
    T.train_ids, T.test_ids = split['seg_train'], split['val']   # train.py validates on T.test_ids
    assert not set(T.train_ids + T.test_ids) & set(split['test'] + split['err_train'])
    T.RESULTS_DIR = os.path.join(C.P2_DIR, 'weights')
    T.LOG_DIR = os.path.join(C.P2_DIR, 'log')
    args = T.parse_args()                       # the default settings of train.py
    args.tag, args.val_interval = 'g09', 1000   # 1000 iterations = one epoch
    T.parse_args = lambda: args
    print('P2: training {} on tiles {}, validating on tiles {}'.format(MODELS, T.train_ids, T.test_ids))
    for model in MODELS:
        args.model = model
        T.main()


if __name__ == '__main__':
    main()
