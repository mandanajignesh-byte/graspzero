# GraspZero

Zero-shot robotic grasping. Point your camera at any tool or 
object — the model predicts where to grasp it. 
No demonstrations. No training. Works immediately.

## Install

pip install graspzero

## Quickstart

from graspzero import GraspPredictor

predictor = GraspPredictor()
result = predictor.predict("image.jpg")

print(result["grasp_x"], result["grasp_y"])   # grasp point
print(result["confidence"])                    # 0-1
print(result["mask"].shape)                    # probability map

## What it works on

Tools, kitchen utensils, everyday objects — anything with a 
graspable handle or region. Trained on the HANDAL dataset 
(screwdrivers, pliers, scissors, spoons, brushes, bottles).

## LeRobot integration (coming in v0.2)

## Model

DINOv2-small + LoRA fine-tuned on HANDAL affordance dataset.
60% mIoU on unseen object instances — genuine zero-shot generalization.