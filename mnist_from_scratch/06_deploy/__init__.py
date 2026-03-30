# 06_deploy package
# Makes this directory a Python package so we can do:
#   python -m 06_deploy.save_load
#   python -m 06_deploy.inference
#   python -m 06_deploy.server

from .save_load import save_model, load_model
from .inference import predict_digit, predict_from_file, display_prediction
