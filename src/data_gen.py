import numpy as np
import pandas as pd


def dataset_gen(rho, d=20, n=1000):

    # parametri gaussiana multivar
    mu = np.zeros(d)
    Sigma = np.eye(d)

    datasets = {}

    for r in rho:
        Z = np.random.multivariate_normal(mean=mu, cov=Sigma, size=n)
        X = np.zeros((n, d))

        # features correlate a coppie
        for j in range(0, d, 2):
            X[:, j] = Z[:, j]
            X[:,j+1] = r*Z[:,j] + np.sqrt(1-r**2)*Z[:,j+1]

        X = pd.DataFrame(X)
        X.to_csv(f"../data/raw/{r}_{d}_{n}.csv", index=False)

        datasets[r] = X

    return datasets