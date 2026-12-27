"""Main-protocol URBSS: fixed initialization, auxiliary MLP, six clusters."""
import random


def select_urbss(features, labels, seed=0):
    import numpy as np
    import torch
    from torch import nn
    from scipy.special import softmax
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_similarity

    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    n = len(labels)
    budget = n * 7 // 8
    if features.ndim != 2 or len(features) != n or budget < 30 or n - 30 < 6:
        raise ValueError('Main URBSS requires a valid candidate pool and a 30-trial initialization')
    initial = np.random.choice(n, size=30, replace=False)
    remaining = np.array([i for i in range(n) if i not in set(initial)])
    model = nn.Sequential(nn.Linear(features.shape[1], 128), nn.ReLU(),
                          nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    X = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long)
    model.train()
    for _ in range(10):
        for i in initial:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(X[i:i+1]), y[i:i+1])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite auxiliary loss')
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        uncertainty = (1 - model(X[remaining]).softmax(1).max(1).values).numpy()
    centers = KMeans(n_clusters=6, n_init=10, random_state=seed).fit(features[remaining]).cluster_centers_
    representativeness = 1 / (2 - cosine_similarity(features[remaining], centers).max(1))
    scores = 0.1 * softmax(uncertainty) + 0.9 * softmax(representativeness)
    selected = np.concatenate([initial, remaining[np.argsort(-scores, kind='stable')[:budget-30]]])
    if len(set(selected)) != budget or set(labels[selected]) != {0, 1}:
        raise ValueError('Invalid selection or a missing selected training class')
    return selected, initial
