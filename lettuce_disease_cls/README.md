# Lettuce Disease Classification (GLCM + HSV + SVM)

This project provides a simple pipeline to identify lettuce leaf diseases from images using texture (GLCM) and color (HSV histogram) features, classified with an SVM. Two optimization methods are included:

- GridSearchCV (scikit-learn) for SVM hyperparameters
- PSO (Particle Swarm Optimization via pyswarms) for SVM hyperparameters

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset layout

Images are expected under a root directory with one subfolder per class:

```
/your_dataset
  /ClassA
    img1.jpg
    img2.jpg
  /ClassB
    img3.jpg
```

## Train (Grid Search)

```bash
python train.py --data /path/to/your_dataset --mode grid --out /workspace/lettuce_disease_cls/models
```

## Train (PSO)

```bash
python train.py --data /path/to/your_dataset --mode pso --out /workspace/lettuce_disease_cls/models
```

## Predict on a single image

```bash
python train.py --predict /path/to/image.jpg --model /workspace/lettuce_disease_cls/models/best_svm_pso.joblib
```

## Notes
- Features: HSV histogram (H/S/V bins) + GLCM props averaged across distances/angles.
- SVM kernel: RBF. Grid/PSO optimize C and gamma.
- Results and the trained pipeline are saved as joblib files.