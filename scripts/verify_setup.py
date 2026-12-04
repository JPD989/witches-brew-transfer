"""Check that our case sampling reproduces Table 4 of the paper on the real CIFAR-10 data.

    python scripts/verify_setup.py --data_path ~/data

For each of the 10 poisonkeys, the target class, poison class AND target id (index in the
CIFAR-10 test set) must match the paper. Run this once before the experiments.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wb.config import CIFAR10_CLASSES, PAPER_CASES
from wb.data import labels_as_numpy, load_cifar10
from wb.threat_model import sample_setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='~/data')
    parser.add_argument('--no_download', action='store_true')
    args = parser.parse_args()

    data = load_cifar10(args.data_path, device='cpu', download=not args.no_download)
    train_labels, test_labels = labels_as_numpy(data.train_y), labels_as_numpy(data.test_y)

    all_ok = True
    print(f'{"poisonkey":>11} | {"target":>10} {"poison":>10} {"target id":>9} | paper says              | ok')
    for case in PAPER_CASES:
        s = sample_setup(train_labels, test_labels, poisonkey=case['poisonkey'], budget=0.01)
        t, p, tid = CIFAR10_CLASSES[s.target_class], CIFAR10_CLASSES[s.intended_class], int(s.target_ids[0])
        ok = (t, p, tid) == (case['target_class'], case['poison_class'], case['target_id'])
        all_ok &= ok
        print(f'{case["poisonkey"]:>11} | {t:>10} {p:>10} {tid:>9} | '
              f'{case["target_class"]:>9} {case["poison_class"]:>8} {case["target_id"]:>5} | {"yes" if ok else "NO"}')
        # sanity checks on the sampled case
        assert test_labels[tid] == s.target_class
        assert (train_labels[s.poison_ids] == s.intended_class).all() and s.num_poisons == 500
    print('\nAll 10 cases match Table 4.' if all_ok else '\nMISMATCH with Table 4 (see above).')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
