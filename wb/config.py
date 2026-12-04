"""Constants of the paper and of the official implementation.

Everything that is "a number taken from the paper / the official code" lives here, so that
the rest of the code never hides a magic constant.

References
----------
Paper : Geiping et al., "Witches' Brew: Industrial Scale Data Poisoning via Gradient Matching", ICLR 2021.
Code  : https://github.com/JonasGeiping/poisoning-gradient-matching (files cited as `forest/...`).
"""

# --------------------------------------------------------------------------------------
# CIFAR-10 normalisation constants, copied from forest/consts.py
# --------------------------------------------------------------------------------------
CIFAR10_MEAN = [0.4914672374725342, 0.4822617471218109, 0.4467701315879822]
CIFAR10_STD = [0.24703224003314972, 0.24348513782024384, 0.26158785820007324]

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# --------------------------------------------------------------------------------------
# The 10 evaluation cases of the paper (Appendix B, Table 4).
# The poisonkey seeds every random choice (target class, intended class, poison ids, target id).
# Our sampling code (wb/threat_model.py) re-implements the official procedure exactly, so running
# with these keys reproduces the paper's cases. `scripts/verify_setup.py` checks this on real data.
# --------------------------------------------------------------------------------------
PAPER_CASES = [
    dict(poisonkey=2000000000, target_class='dog',        poison_class='frog',     target_id=8745),
    dict(poisonkey=2100000000, target_class='frog',       poison_class='truck',    target_id=1565),
    dict(poisonkey=2110000000, target_class='frog',       poison_class='bird',     target_id=2138),
    dict(poisonkey=2111000000, target_class='airplane',   poison_class='dog',      target_id=5036),
    dict(poisonkey=2111100000, target_class='airplane',   poison_class='ship',     target_id=1183),
    dict(poisonkey=2111110000, target_class='cat',        poison_class='airplane', target_id=7352),
    dict(poisonkey=2111111000, target_class='automobile', poison_class='frog',     target_id=3544),
    dict(poisonkey=2111111100, target_class='truck',      poison_class='cat',      target_id=3676),
    dict(poisonkey=2111111110, target_class='automobile', poison_class='ship',     target_id=9882),
    dict(poisonkey=2111111111, target_class='automobile', poison_class='cat',      target_id=3028),
]
PAPER_POISONKEYS = [case['poisonkey'] for case in PAPER_CASES]

# --------------------------------------------------------------------------------------
# Numbers reported in the paper that we compare against (avg. poison success over the 10 cases,
# each evaluated on 8 freshly trained victims; +- standard error).
# --------------------------------------------------------------------------------------
PAPER_RESULTS = {
    'resnet18_eps16_b1_R8_K1':      dict(success=90.00, se=3.87, source='Table 2 (ResNet-18, eps=16, budget 1%)'),
    'resnet18_eps16_b1_R8_K1_t1':   dict(success=91.25, se=6.14, source='Table 1, last row / Table 8 baseline'),
    'resnet18_no_diff_aug':         dict(success=32.50, se=12.27, source='Table 1, row 2 (no diff. aug., victim augments)'),
    'resnet18_no_aug_anywhere':     dict(success=100.0, se=0.00, source='Table 1, row 1 (no aug. anywhere)'),
    'resnet18_euclidean':           dict(success=61.25, se=9.75, source='Table 8 (Euclidean loss)'),
    'resnet18_M50':                 dict(success=40.00, se=10.87, source='Table 8 (M = 50 steps)'),
    'resnet18_cw':                  dict(success=77.50, se=9.32, source='Table 8 (Carlini-Wagner loss)'),
    'convnet_eps32':                dict(success=86.25, se=9.43, source='Table 2 (ConvNet, eps=32)'),
    'clean_val_acc_resnet18':       dict(success=92.2, se=0.1, source='Table 10 (clean val. acc. of poisoned ResNet-18)'),
}

# --------------------------------------------------------------------------------------
# Victim training recipe (Appendix B.2 and forest/victims/optimization_strategy.py, "conservative").
# --------------------------------------------------------------------------------------
TRAIN_DEFAULTS = dict(
    epochs=40,
    batch_size=128,
    lr=0.1,                 # x0.1 for "brittle" nets (ConvNet, MobileNet, VGG), see BRITTLE_NETS
    momentum=0.9,
    nesterov=True,
    weight_decay=5e-4,
    gamma=0.1,              # learning-rate drop factor
)
BRITTLE_NETS = ['convnet', 'mobilenet', 'vgg', 'alexnet']

# --------------------------------------------------------------------------------------
# Brewing defaults (Section 5 of the paper + forest/options.py).
# --------------------------------------------------------------------------------------
BREW_DEFAULTS = dict(
    eps=16,                 # l_inf bound, in 0..255 pixel units
    budget=0.01,            # fraction of the training set that is poisoned (1% = 500 images)
    restarts=8,             # R
    attackiter=250,         # M
    tau=0.1,                # signAdam step size (in normalised-pixel units)
    pbatch=512,             # poison batch size during brewing
    loss='similarity',      # cosine similarity, eq. (3)
    target_criterion='cross-entropy',
    init='randn',
)
