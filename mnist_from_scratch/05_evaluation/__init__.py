# 05_evaluation package
# Makes this directory a Python package so we can do:
#   python -m 05_evaluation.evaluate
#   python -m 05_evaluation.visualise

from .evaluate import evaluate_model
from .visualise import (
    plot_loss_curves,
    plot_accuracy_curves,
    plot_training_history,
    plot_sample_predictions,
    plot_confusion_matrix,
)
