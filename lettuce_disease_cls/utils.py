import os
import cv2
import numpy as np
from typing import List, Tuple
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from joblib import dump, load
from feature_extractor import extract_features, read_image


def list_images_by_class(root_dir: str) -> Tuple[List[str], List[int], List[str]]:
    class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    image_paths: List[str] = []
    labels: List[int] = []
    for idx, cname in enumerate(class_names):
        class_dir = os.path.join(root_dir, cname)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                image_paths.append(os.path.join(class_dir, fname))
                labels.append(idx)
    return image_paths, labels, class_names


def build_dataset(root_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    image_paths, labels, class_names = list_images_by_class(root_dir)
    X_list: List[np.ndarray] = []
    y = np.array(labels, dtype=np.int64)
    for p in tqdm(image_paths, desc="Extracting features"):
        img = read_image(p)
        feats = extract_features(img)
        X_list.append(feats)
    X = np.vstack(X_list)
    return X, y, class_names


def save_model(model, path: str, class_names: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump({"model": model, "classes": class_names}, path)


def load_model(path: str):
    data = load(path)
    return data["model"], data["classes"]