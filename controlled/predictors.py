"""Predictor comparison with the same complete-batch contrast MSE objective."""
import copy
import os
import time
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import least_squares
from .processes import cvd_time


def center(a):
    return a-a.mean(axis=1, keepdims=True)


def loss(pred, truth):
    return float(np.mean(center(pred-truth)**2))


class KnownPredictor:
    def __init__(self, kind):
        self.kind = kind
        self.configuration = {"kind": kind, "fitting": "none"}

    def fit(self, train, dev):
        self.average = float(train.y.mean())
        return self

    def predict(self, data):
        if self.kind == "recipe": return data.recipe
        if self.kind == "physics": return data.physics
        return np.full_like(data.recipe, self.average)


class ContrastRidge:
    def __init__(self, linear=False):
        self.linear = linear

    def fit(self, train, dev):
        best = None
        self.candidates = []
        for degree in ((1,) if self.linear else (1, 2, 3)):
            feature = PolynomialFeatures(degree, include_bias=False)
            z = feature.fit_transform(train.x.reshape(-1, train.x.shape[-1]))
            z = z.reshape(*train.y.shape, -1)
            z = center(z)
            target = center(train.y-train.physics)
            for penalty in (1., 10.):
                reg = Ridge(alpha=penalty, fit_intercept=False).fit(
                    z.reshape(-1, z.shape[-1]), target.ravel())
                self.feature, self.reg = feature, reg
                score = loss(self.predict(dev), dev.y)
                self.candidates.append({"degree": degree, "penalty": penalty, "dev_loss": score})
                if best is None or score < best[0]:
                    best = score, feature, reg, degree, penalty
        _, self.feature, self.reg, degree, penalty = best
        self.configuration = {"degree": degree, "penalty": penalty,
            "objective": "mean squared complete-batch duration contrasts",
            "candidates": self.candidates}
        return self

    def predict(self, data):
        z = self.feature.transform(data.x.reshape(-1, data.x.shape[-1]))
        correction = self.reg.predict(z).reshape(data.y.shape)
        return data.physics+correction


class PhysicsID:
    """Fit CVD rate-law parameters on the training batches."""
    def fit(self, train, dev):
        x, y = train.x, train.y
        def residual(theta):
            return center(cvd_time(x, *theta)-y).ravel()
        fit = least_squares(residual, x0=[.6, 1., .4],
                            bounds=([.05, .1, .02], [2., 3., 2.]),
                            max_nfev=100, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        self.theta = fit.x
        self.configuration = {"parameters": fit.x.tolist(), "success": bool(fit.success),
            "objective": "mean squared complete-batch duration contrasts",
            "evaluations": int(fit.nfev), "training_batches": len(x)}
        return self

    def predict(self, data):
        return cvd_time(data.x, *self.theta)


class ContrastMLP:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, train, dev):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        flat = train.x.reshape(-1, train.x.shape[-1])
        self.mean, self.scale = flat.mean(0), np.maximum(flat.std(0), 1e-6)
        self.output_scale = max(1., float(np.sqrt(np.mean(center(train.y-train.physics)**2))))
        self.net = torch.nn.Sequential(torch.nn.Linear(flat.shape[-1], 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)).to(self.device)
        tx = torch.as_tensor((train.x-self.mean)/self.scale, dtype=torch.float32, device=self.device)
        target = torch.as_tensor(center(train.y-train.physics)/self.output_scale,
                                 dtype=torch.float32, device=self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=.002)
        self.candidates = []
        best = None
        for step in range(2400):
            idx = torch.randint(len(tx), (128,), device=self.device)
            out = self.net(tx[idx]).squeeze(-1)
            out = out-out.mean(1, keepdim=True)
            objective = torch.mean((out-target[idx])**2)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            if step+1 in (600, 1200, 2400):
                self.net.eval()
                score = loss(self.predict(dev), dev.y)
                self.candidates.append({"updates": step+1, "dev_loss": score})
                if best is None or score < best[0]:
                    best = score, copy.deepcopy(self.net.state_dict()), step+1
                self.net.train()
        self.net.load_state_dict(best[1])
        self.net.eval()
        self.configuration = {"widths": [64, 64], "activation": "SiLU", "selected_updates": best[2],
            "maximum_updates": 2400, "seed": self.seed, "candidates": self.candidates,
            "objective": "mean squared complete-batch duration contrasts"}
        return self

    def predict(self, data):
        import torch
        prediction = []
        with torch.no_grad():
            for first in range(0, len(data.x), 512):
                tx = torch.as_tensor((data.x[first:first+512]-self.mean)/self.scale,
                                     dtype=torch.float32, device=self.device)
                prediction.append(self.net(tx).squeeze(-1).cpu().numpy())
        return data.physics+self.output_scale*np.concatenate(prediction)


class ContrastTree:
    """Gradient boosting for the centered batch loss."""
    def __init__(self, seed):
        self.seed = seed

    def fit(self, train, dev):
        rng = np.random.default_rng(self.seed)
        best = None
        self.candidates = []
        flat = train.x.reshape(-1, train.x.shape[-1])
        dflat = dev.x.reshape(-1, dev.x.shape[-1])
        for depth in (3, 5):
            prediction, dp = train.physics.copy(), dev.physics.copy()
            trees = []
            for iteration in range(160):
                residual = center(train.y-prediction)
                idx = rng.choice(len(train.x), min(1024, len(train.x)), replace=False)
                tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20,
                                              random_state=self.seed+iteration)
                tree.fit(train.x[idx].reshape(-1, flat.shape[-1]), residual[idx].ravel())
                direction = tree.predict(flat).reshape(train.y.shape)
                projected = center(direction)
                denominator = np.sum(projected**2)
                step = 0. if denominator < 1e-12 else .1*np.sum(residual*projected)/denominator
                prediction += step*direction
                dp += step*tree.predict(dflat).reshape(dev.y.shape)
                trees.append((float(step), tree))
                if iteration+1 in (80, 160):
                    score = loss(dp, dev.y)
                    self.candidates.append({"depth": depth, "trees": iteration+1, "dev_loss": score})
                    if best is None or score < best[0]:
                        best = score, list(trees), depth, iteration+1
        self.trees = best[1]
        self.configuration = {"selected_depth": best[2], "selected_trees": best[3],
            "candidates": self.candidates, "batch_subsample": 1024, "shrinkage": .1,
            "objective": "mean squared complete-batch duration contrasts"}
        return self

    def predict(self, data):
        prediction = data.physics.copy()
        flat = data.x.reshape(-1, data.x.shape[-1])
        for weight, tree in self.trees:
            prediction += weight*tree.predict(flat).reshape(data.y.shape)
        return prediction


def fit_predictor(name, train, dev, seed):
    start = time.perf_counter()
    if name in ("constant", "recipe", "physics"): model = KnownPredictor(name)
    elif name == "physics_id": model = PhysicsID()
    elif name in ("ridge", "linear"): model = ContrastRidge(name == "linear")
    elif name == "mlp": model = ContrastMLP(seed)
    elif name == "tree": model = ContrastTree(seed)
    else: raise ValueError(name)
    model.fit(train, dev)
    return model, time.perf_counter()-start
