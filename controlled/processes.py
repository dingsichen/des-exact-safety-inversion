"""Generators for synthetic CVD and Friedman batches."""
from dataclasses import dataclass
import numpy as np
from sklearn.datasets import make_friedman1, make_friedman2

KB = 8.617333262145e-5  # eV / kelvin
TREF = 900.0
DOMAINS = ("cvd_mixed", "friedman1", "friedman2", "cvd_matched")


@dataclass
class Batch:
    x: np.ndarray
    y: np.ndarray
    recipe: np.ndarray
    physics: np.ndarray


def cvd_time(x, reaction_weight=.6, energy=1.0, transport_weight=.4):
    """Compute duration from the reference recipe and the process features.

    v = (1/k_s + 1/h_g)^(-1) C/N_f. The recipe stores reference
    thickness/rate. Weights are fitted when identification is requested.
    """
    nominal = 50*x[..., 0]
    reciprocal_temperature = x[..., 1]
    flow, concentration = x[..., 2], x[..., 3]
    return nominal*(reaction_weight*np.exp(energy*reciprocal_temperature)
                    + transport_weight/flow)/concentration


def generate(domain, seed, batches, n):
    rng = np.random.default_rng(seed)
    nominal = rng.uniform(30., 70., (batches, n))
    if domain.startswith("cvd"):
        temperature = rng.uniform(840., 960., (batches, n))
        flow = rng.uniform(.6, 2., (batches, n))
        concentration = rng.uniform(.7, 1.3, (batches, n))
        nuisance = rng.uniform(-1., 1., (batches, n))
        x = np.stack((nominal/50., (1/temperature-1/TREF)/KB,
                      flow, concentration, nuisance), axis=-1)
        physics = cvd_time(x)
        # A batch sensor-temperature offset affects different module durations
        # differently. It cannot be removed as an additive common duration.
        actual_temperature = temperature+rng.normal(0., 2., (batches, 1))
        actual_x = x.copy()
        actual_x[..., 1] = (1/actual_temperature-1/TREF)/KB
        if domain == "cvd_matched":
            mean = cvd_time(actual_x)
        else:
            # Vary the reaction and transport coefficients from their nominal values.
            mean = cvd_time(actual_x, .6, 1.2, .6)
    elif domain == "friedman1":
        features, signal = make_friedman1(n_samples=batches*n, n_features=5,
                                          noise=0., random_state=seed+371)
        x = np.concatenate((nominal[..., None]/50.,
                            features.reshape(batches, n, 5)), axis=-1)
        physics = nominal.copy()
        mean = nominal+signal.reshape(batches, n)
        mean *= np.exp(rng.normal(0., .025, (batches, 1)))
    elif domain == "friedman2":
        features, signal = make_friedman2(n_samples=batches*n, noise=0.,
                                          random_state=seed+371)
        features /= np.array([100., 560*np.pi, 1., 11.])
        x = np.concatenate((nominal[..., None]/50.,
                            features.reshape(batches, n, 4)), axis=-1)
        physics = nominal.copy()
        mean = nominal+signal.reshape(batches, n)/20.
        mean *= np.exp(rng.normal(0., .025, (batches, 1)))
    else:
        raise ValueError(domain)
    y = np.maximum(1., mean+rng.normal(0., .8, (batches, n)))
    return Batch(x.astype(np.float64), y.astype(np.float64), nominal, physics)


def model_names(domain):
    common = ("constant", "recipe", "ridge", "mlp", "tree")
    return common+("physics", "physics_id") if domain.startswith("cvd") else common+("linear",)
