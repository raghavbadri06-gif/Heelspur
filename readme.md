

> 
> > **Note:** This work has been ***Published*** in the ***Biomedical Signal Processing and Control*** journal, Elsevier.
> >
> > Note on Repository Access

**We apologize for any inconvenience caused when accessing the repository link provided in the manuscript. In some cases, the trailing full stop (period) may be included when clicking the link, preventing it from opening the correct webpage.**

Please remove the trailing punctuation if you encounter this issue and access the repository using the link below.

Repository: https://github.com/raghavbadri06-gif/Heelspur

**Thank you for visiting our repository. We warmly welcome you!**

The framework has been named as SCA-Net. This repository has all the models that are used and compared in this study, namely:

- **Model 1:** EfficientNet-B0 + CBAM + Global Gate
- **Model 2:** DINOv2 + CBAM  + Global Gate
- **Model 3:** ConvNeXt-Tiny + CBAM + Global Gate
- **Model 4:** ConvNeXt-Tiny + CBAM + Global Gate+ PSO(10 particles, 10 Iterations)
- **Model 5:** SCA-Net (Proposed) ( ConvNeXt-Tiny + CBAM + Global Gate+ PSO(10 particles, 20 Iterations))
- A progressive Ablation was performed by analysing this study on ConvNeXt tiny baselines and ConvNeXt tiny integrated with CBAM + Global Gate
- ** To further evaluate the achieved performance metrics of SCA-Net the results are compared with Bayesian (with TPE) optimisation ** 

The data used in this study were acquired from an open-source repository known as Kaggle, https://www.kaggle.com/datasets/osamahtaher/heel-dataset 

1. Overview

This repository implements SCA-Net for automated heel spur classification from foot X-ray images.

Classes:
- heelspur
- normal
- sever


The framework integrates ConvNeXt-Tiny backbone, CBAM attention, PSO hyperparameter optimization, multi-stage feature extraction, 
and OCR-based clinical metadata extraction.

---

2. Environment

Tested configuration:

- Python 3.12+
- PyTorch 2.5+
- CUDA-enabled GPU (recommended)

Install dependencies:

```bash
pip install torch torchvision timm numpy pandas matplotlib seaborn scikit-learn scipy opencv-python pytesseract pyswarm pytorch-grad-cam pillow, these are done
till the branch attribution extraction process.
For the statistical analysis matlab was used in this study
#dataset
Dataset: https://www.kaggle.com/datasets/osamahtaher/heel-dataset
Normal: 1,842 images Heel Spur: 1,316 images Sever (Heel Spur Complications): 798 images

4. Dataset Structure
Organise the data exactly as follows:

text
Traininghs/
├── heelspur/
│   ├── image1.jpg
│   └── ...
├── normal/
│   ├── image1.jpg
│   └── ...
└── sever/
│   ├── image1.jpg
│   └── ...
The code automatically performs stratified split: 70% train, 15% validation, 15% test

6. Running the Experiments
Execute:

bash
python filename.py

This will automatically:

Run PSO hyperparameter optimization (5 parameters, 20 iterations)

Train the full model with optimized hyperparameters (25 epochs)

Perform test evaluation

Generate Grad-CAM visualisations

Compute branch stage-wise gradient-based attribution scores

Extract OCR metadata from images

Save all results and metrics

No additional scripts are required.

7. Outputs
All outputs are saved in the specified RESULTS directory:

text
RESULTS/
├── classification_report.csv
├── confusion_matrix.png
├── roc_curves.png
├── accuracy.png
├── loss.png
├── pso_optimization_history.csv
├── optimal_hyperparameters_pso.csv
├── model_final.pth
├── gradcam_visualizations/
│   └── *_gradcam.png
├── branch_contributions.csv(attribution scores)
├── stage_contributions/  #attributions
│   ├── stage_analysis.csv
│   ├── stage_statistics.csv
│   └── stage_weights.png
├── overall_metrics.csv
└── computation_costs.csv


## Citation

If you wish to reference this work, cite this article.

B. Raghavan, B. Madhavan, Hariprasath G, S. Venkatesh, Rengarajan Amirtharajan, Hierarchical visual attention and stage-wise attribution interpretation for heel spur classification in radiographic images,
Biomedical Signal Processing and Control, Volume 130, 2027, 111574, ISSN 1746-8094 https://doi.org/10.1016/j.bspc.2026.111574) 






