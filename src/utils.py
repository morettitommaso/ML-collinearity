from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from .student import StudentNetwork, train_student
from .teacher import TeacherNetwork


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



def integrated_gradients(model, X, baseline=None, steps=50, batch_size=128):

    model.eval()

    if baseline is None:

        # vettore nullo come baseline
        baseline = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)

    attributions = []

    for start in range(0, len(X), batch_size):
        X_batch = X[start:start + batch_size]
        alphas = torch.linspace(0, 1, steps, device=X.device)

        interpolated = (
            baseline.unsqueeze(0).unsqueeze(0)
            + alphas[:, None, None] * (X_batch.unsqueeze(0) -baseline.unsqueeze(0).unsqueeze(0))
        ) # path from x to x'

        interpolated = interpolated.reshape(-1, X.shape[1])
        interpolated.requires_grad_(True)

        logits = model(interpolated)
        margin = logits[:, 1] - logits[:, 0]

        gradients = torch.autograd.grad(outputs=margin.sum(), inputs=interpolated)[0]
        gradients = gradients.reshape(steps, len(X_batch), X.shape[1])

        # Trapezoidal integration
        avg_gradients = (gradients[:-1] + gradients[1:]).mean(dim=0) / 2
        ig = (X_batch - baseline) * avg_gradients

        attributions.append(ig.detach())

    return torch.cat(attributions, dim=0)


def run_experiments(
    datasets,
    R=20,
    hidden_dim=10,
    epochs=100,
    batch_size=32,
    learning_rate=0.001,
    weight_decay=0.0001,
    ig_steps=50,
    seed=42
):

    first_df = next(iter(datasets.values()))
    feature_cols = [c for c in first_df.columns if c.startswith("x_")]

    d = len(feature_cols)
    n = len(first_df)
    indices = np.arange(n)

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed
    )

    results = []
    attributions = {}

    for rho, df in datasets.items():

        print(f"Running rho = {rho}")

        X = df[feature_cols].to_numpy(dtype=np.float32)
        y = df[["p_0", "p_1"]].to_numpy(dtype=np.float32)

        X = torch.tensor(X, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test = X[test_idx]

        attributions[rho] = []

        for r in range(R):
            student_seed = 1000 + r

            student = StudentNetwork(
                input_dim=d,
                hidden_dim=hidden_dim,
                output_dim=2,
                seed=student_seed
            )

            metrics = train_student(
                student=student,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                learning_rate=learning_rate,
                batch_size=batch_size,
                weight_decay=weight_decay,
                epochs=epochs,
                seed=student_seed
            )

            IG = integrated_gradients(model=student, X=X_test, steps=ig_steps)
            global_importance = (IG.abs().mean(dim=0))

            attributions[rho].append(global_importance.cpu().numpy())

            results.append({
                "rho": rho,
                "seed": student_seed,
                **metrics
            })

    results = pd.DataFrame(results)

    return results, attributions

def calculate_stability(importance_matrix):

    R, d = importance_matrix.shape
    individual_corr = [] # individual feature stability

    for i, j in combinations(range(R), 2):
        corr = spearmanr(importance_matrix[i], importance_matrix[j]).statistic
        if np.isfinite(corr): individual_corr.append(corr)

    individual_stability = np.median(individual_corr)


    group_importance = importance_matrix.reshape(R, d // 2, 2).sum(axis=2)
    group_corr = [] # group-level feature importance

    for i, j in combinations(range(R), 2):
        corr = spearmanr(group_importance[i], group_importance[j]).statistic
        if np.isfinite(corr): group_corr.append(corr)

    group_stability = np.median(group_corr)

    return {
        "individual_stability": individual_stability,
        "group_stability": group_stability
    }


def charts_metrics(results, attributions):

    summary = []

    for rho, group in results.groupby("rho"):

        importance_matrix = np.stack(attributions[rho])
        stability = calculate_stability(importance_matrix)

        summary.append({
            "rho": rho,
            "val_loss_mean":group["val_loss"].mean(),
            "val_loss_std":group["val_loss"].std(),
            "val_agreement_mean":group["val_agreement"].mean(),
            "val_agreement_std":group["val_agreement"].std(),
            "generalization_gap_mean":group["generalization_gap"].mean(),
            **stability
        })

    return pd.DataFrame(summary).sort_values("rho")
