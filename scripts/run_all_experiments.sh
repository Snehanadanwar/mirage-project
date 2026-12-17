#!/usr/bin/env bash
# Runs every MIRAGE experiment in sequence and rebuilds the paper tables.
# Sizes below are set for a laptop (Apple M-series / single GPU, ~3-4 h total).
# On Kaggle/Colab you can remove the --max-* caps for full-size runs.
#
#   bash scripts/run_all_experiments.sh            # text + image + audio (+ video if data/video exists)
#   SKIP_TEXT=1 bash scripts/run_all_experiments.sh   # skip a modality
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
LOG=results/logs; mkdir -p "$LOG"
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$PY" -m "$@" > "$LOG/$name.log" 2>&1 \
        && grep -E "^\[(text|image|audio|video)/" "$LOG/$name.log" | tail -1 || { echo "FAILED: $name (see $LOG/$name.log)"; tail -5 "$LOG/$name.log"; }; }

if [ -z "${SKIP_TEXT:-}" ]; then
  run text_tfidf   mirage.text_detector --model tfidf --max-eval 2000
  run text_gltr    mirage.text_detector --model gltr --max-per-class 3000 --max-eval 1500
  run text_roberta mirage.text_detector --model roberta --max-per-class 5000 --max-eval 2000 --epochs 2
  for d in reddit_eli5 open_qa wiki_csai finance medicine; do
    run text_roberta_from_$d mirage.text_detector --model roberta --train-domain $d --max-per-class 1500 --max-eval 1000 --epochs 2
  done
fi

if [ -z "${SKIP_IMAGE:-}" ] && [ -d data/cifake ]; then
  run image_fft      mirage.image_detector --data data/cifake --model fft --max-per-class 20000
  run image_cnn      mirage.image_detector --data data/cifake --model cnn --epochs 5 --workers 4
  run image_resnet18 mirage.image_detector --data data/cifake --model resnet18 --epochs 3 --max-per-class 25000 --workers 4
  run image_effnet   mirage.image_detector --data data/cifake --model efficientnet_b0 --epochs 3 --max-per-class 15000 --workers 4
  run image_resnet18_aug mirage.image_detector --data data/cifake --model resnet18 --epochs 3 --max-per-class 25000 --robust-aug --workers 4
fi

if [ -z "${SKIP_IMAGE:-}" ] && [ -d data/genimage/val ]; then   # unseen-generator test
  run image_fft_genimage      mirage.image_detector --data data/genimage --format genimage --model fft --fft-size 64
  run image_resnet18_genimage mirage.image_detector --data data/genimage --format genimage --model resnet18 --epochs 5 --workers 4
fi

if [ -z "${SKIP_AUDIO:-}" ]; then
  while [ ! -s data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt ]; do
    echo "waiting for ASVspoof download..."; sleep 60; done
  run audio_lfcc   mirage.audio_detector --data data/LA --model lfcc --max-eval-per-system 1000
  run audio_w2v    mirage.audio_detector --data data/LA --model w2v --max-train-per-system 800 --max-eval-per-system 500
  run audio_melcnn mirage.audio_detector --data data/LA --model melcnn --epochs 8 --max-eval-per-system 1000
  run audio_melcnn_trim mirage.audio_detector --data data/LA --model melcnn --epochs 8 --max-eval-per-system 1000 --trim-silence
fi

if [ -z "${SKIP_VIDEO:-}" ] && [ -d data/video ]; then
  run video_fft      mirage.video_detector --data data/video --model fft
  run video_frame    mirage.video_detector --data data/video --model frame
  run video_temporal mirage.video_detector --data data/video --model temporal
  for m in Deepfakes Face2Face FaceSwap NeuralTextures; do
    [ -d data/video/fake/$m ] && run video_temporal_holdout_$m mirage.video_detector --data data/video --model temporal --holdout-method $m
  done
fi

"$PY" scripts/make_tables.py
echo "=== $(date +%H:%M:%S) all done"
