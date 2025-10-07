# Semi-Supervised Instance Segmentation for Sparse Annotations (Turkeys Dataset)

## Project Overview

This repository contains a semi-supervised learning pipeline for instance segmentation of turkeys in barn environments using YOLOv8. The project addresses the challenge of sparse annotations where each image contains 30-40 turkeys but only 1-2 are manually labeled.

## Objective

Train a YOLOv8-based instance segmentation model that can detect and segment all turkeys in barn environment images, despite having only sparse annotations (1-2 labeled turkeys per image out of 30-40 actual turkeys).

## Methodology

### Semi-Supervised Iterative Pseudo-Labeling Pipeline

We implemented a self-training loop with the following sequence:

1. **Initial Training** - Train YOLOv8 on sparse manual annotations
2. **Pseudo-Label Generation** - Use trained model to generate high-confidence predictions
3. **Label Merging** - Combine original and pseudo-labels with duplicate removal
4. **Retraining** - Retrain model on the expanded dataset
5. **Iteration** - Repeat steps 2-4 for multiple iterations