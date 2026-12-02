# MediScan AI | MRI Image Segmentation

Deep learning experiments for brain tumor, cardiac and prostate MRI segmentation.

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)

## Project overview

The notebooks explore segmentation of anatomical structures and tumors in MRI using DeepLabV3+ and attention-based approaches.

| Task | Training notebook | Inference |
| --- | --- | --- |
| Brain tumor | [Training](Brain_Tumor_Segmentation_final_NIfTI_DeepLabV3Plus.ipynb) | [Inference](brain_inference_enhanced%20%281%29.ipynb) |
| Cardiac | [Training](Heart_Segmentation_Attention_final_DeepLabV3Plus_%282%29.ipynb) | [Inference](heart_inference_enhanced.ipynb) |
| Prostate | [Training](Prostate_Segmentation_Attention_final_DeepLabV3Plus.ipynb) | [Inference](prostate_inference_enhanced.ipynb) |

## Reproduce the experiments

Open the relevant notebook in Jupyter or Colab, review its dependencies and dataset paths, and execute preprocessing, training and evaluation in order. Inference notebooks may require trained checkpoints.

## Evaluation and limitations

Consult the notebook outputs for task-specific metrics and evaluation protocols. Results across datasets should not be treated as directly comparable. This is a research project, not a clinically validated diagnostic product.


## Original project description

# Medical-Image-Analysis
AI based Brain Tumor Detection and Heart Segmentation using MRI images
