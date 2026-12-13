import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .teacher import TeacherNetwork
from .student import StudentNetwork, train_student


def dataset_gen(rho, d=20, n=1000, h=10,  seed=42):

    rng = np.random.default_rng(seed)

    Z = rng.standard_normal(size=(n, d))

    teacher = TeacherNetwork(
        input_dim=d,
        hidden_dim=h,
        output_dim=2,
        sigma_w=1.0,
        sigma_v=1.0,
        seed=seed
    )

    datasets = {}

    for r in rho:
        X = np.zeros((n, d))

        # features correlate a coppie
        for j in range(0, d, 2):
            X[:, j] = Z[:, j]
            X[:,j+1] = r*Z[:,j] + np.sqrt(1-r**2)*Z[:,j+1]

        # teacher predictions
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            probs = teacher.predict_proba(X_tensor).numpy()

        feature_cols = [f"x_{j}" for j in range(d)]
        df = pd.DataFrame(X, columns=feature_cols)

        df["p_0"] = probs[:, 0]
        df["p_1"] = probs[:, 1]

        df.to_csv(f"../data/raw/{r}_{d}_{n}.csv", index=False)

        datasets[r] = df

    return datasets


def run_experiment():
    return True