#!/usr/bin/env bash
set -e
echo "Example pipeline:"
echo "1) build episodes with scripts in src/data/"
echo "2) train SGTDM with src/models/train_sgtdm.py"
echo "3) export predictions with src/eval/export_predictions.py"
echo "4) compute metrics with src/eval/compute_metrics.py"
