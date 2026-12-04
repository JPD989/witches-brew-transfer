"""Sampling of one poisoning case: target image, intended (adversarial) class, poison images.

This is a faithful re-implementation of `Kettle.random_construction` in the official code
(forest/data/kettle.py). The order of the numpy random calls is kept identical, so the same
`poisonkey` gives the same case as in the paper (Table 4). Checked in tests/test_core.py
(classes) and scripts/verify_setup.py (target ids, needs the real dataset).

Threat model "single-class" (the one used in the paper's CIFAR-10 experiments):
    * a random target class and a random *different* intended class are drawn,
    * all poisons are drawn from the intended class (so their correct label IS the adversarial
      label: the attack is clean-label),
    * the target is a random image of the target class from the CIFAR-10 *test* set.
"""

from dataclasses import dataclass, field, asdict

import numpy as np

from .utils import set_random_seed


@dataclass
class PoisonSetup:
    poisonkey: int
    threatmodel: str
    budget: float
    target_class: int
    intended_class: int           # = adversarial label y_adv
    poison_class: int             # class the poisons are drawn from (= intended class for single-class)
    poison_ids: np.ndarray        # indices into the CIFAR-10 training set
    target_ids: np.ndarray        # indices into the CIFAR-10 test set
    class_names: list = field(default_factory=list)

    @property
    def num_poisons(self):
        return len(self.poison_ids)

    def describe(self):
        names = self.class_names or [str(i) for i in range(10)]
        poison = names[self.poison_class] if self.poison_class is not None else 'all classes'
        return (f'poisonkey={self.poisonkey} | target id(s) {list(map(int, self.target_ids))} '
                f'(class {names[self.target_class]}) -> intended class {names[self.intended_class]} | '
                f'{self.num_poisons} poisons from {poison} (budget {self.budget:.2%})')

    def to_dict(self):
        d = asdict(self)
        d['poison_ids'] = [int(i) for i in self.poison_ids]
        d['target_ids'] = [int(i) for i in self.target_ids]
        return d


def sample_setup(train_labels, test_labels, poisonkey=None, budget=0.01, num_targets=1,
                 threatmodel='single-class', num_classes=10, class_names=None):
    """Draw a poisoning case exactly like the official code.

    Parameters
    ----------
    train_labels, test_labels : 1-d numpy arrays of labels in the canonical CIFAR-10 order
    poisonkey : int or None. None draws a fresh random key.
    """
    if poisonkey is None:
        poisonkey = np.random.randint(0, 2**32 - 1)
    poisonkey = int(poisonkey)
    set_random_seed(poisonkey)

    # ---- 1) classes  (Kettle._parse_threats_randomly) ----------------------------------
    target_class = np.random.randint(num_classes)
    other_classes = list(range(num_classes))
    other_classes.remove(target_class)
    intended_class = int(np.random.choice(other_classes))

    if threatmodel == 'single-class':
        poison_class = intended_class
    elif threatmodel == 'third-party':
        other_classes.remove(intended_class)
        poison_class = int(np.random.choice(other_classes))
    elif threatmodel == 'random-subset':
        poison_class = None
    else:
        raise ValueError(f'Unknown threat model {threatmodel}')

    # ---- 2) poison images  (Kettle._choose_poisons_randomly) ----------------------------
    num_poisons = int(np.ceil(budget * len(train_labels)))
    if poison_class is not None:
        candidate_ids = [i for i in range(len(train_labels)) if train_labels[i] == poison_class]
    else:
        candidate_ids = list(range(len(train_labels)))
    if len(candidate_ids) < num_poisons:
        print(f'Warning: budget too large, reduced to {len(candidate_ids)} poisons.')
        num_poisons = len(candidate_ids)
    poison_ids = np.random.choice(candidate_ids, size=num_poisons, replace=False)

    # ---- 3) target image(s), from the test set ------------------------------------------
    candidate_targets = [i for i in range(len(test_labels)) if test_labels[i] == target_class]
    target_ids = np.random.choice(candidate_targets, size=num_targets, replace=False)

    return PoisonSetup(poisonkey=poisonkey, threatmodel=threatmodel, budget=budget,
                       target_class=int(target_class), intended_class=intended_class,
                       poison_class=poison_class, poison_ids=np.asarray(poison_ids, dtype=np.int64),
                       target_ids=np.asarray(target_ids, dtype=np.int64),
                       class_names=list(class_names) if class_names is not None else [])
