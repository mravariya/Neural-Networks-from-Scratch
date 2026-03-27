# 01_data package
# Makes this directory a Python package so we can do:
#   python -m 01_data.download
#   python -m 01_data.loader
#   from 01_data.loader import load_mnist

from .loader import load_mnist, load_images, load_labels
from .download import download_mnist
