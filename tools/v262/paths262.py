"""Experiment and report roots shared by the training and evaluation commands."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("V262_EXPERIMENTS", "experiments/v262"))
REPORT = Path(os.environ.get("V262_REPORT", "video_outputs/v262"))
