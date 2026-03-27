# 02_etl package
# Makes this directory a Python package so we can do:
#   python -m 02_etl.preprocess
#   python -m 02_etl.augment
#   from 02_etl.preprocess import prepare_mnist

from .preprocess import (
    normalise,
    flatten,
    one_hot_encode,
    train_val_split,
    prepare_mnist,
)

from .augment import (
    shift_image,
    add_noise,
    augment_batch,
)
