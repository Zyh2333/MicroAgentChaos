"""Multivariate BOCPD for the BARO stage of GALA+ (§3.1.1).

Follows the BARO artifact's Student-t run-length model and hazard (1/50).
The scatter inverse and its determinant are updated by rank-one identities.
"""
import numpy as np
from scipy.special import gammaln, logsumexp


def change_points(values, hazard=1 / 50):
    dimensions = values.shape[1]
    if len(values) < 3 or not dimensions:
        return []
    prior = np.eye(dimensions)[None, :, :]
    precision = prior.copy()
    means = np.zeros((1, dimensions))
    log_det = np.zeros(1)
    log_run = np.zeros(1)
    previous = 0
    changes = []
    for index, sample in enumerate(values):
        kappa = np.arange(1, index + 2, dtype=float)
        df = kappa + 1
        coefficient = kappa / (kappa + 1)
        delta = sample - means
        projected = np.einsum("rij,rj->ri", precision, delta)
        distance = np.maximum(0, np.einsum("ri,ri->r", delta, projected))
        # Student-t shape is scatter / (coefficient * degrees of freedom).
        log_predictive = (gammaln((df + dimensions) / 2) - gammaln(df / 2)
                          - (dimensions * np.log(np.pi / coefficient) + log_det) / 2
                          - (df + dimensions) / 2 * np.log1p(coefficient * distance))
        joint = log_run + log_predictive
        log_run = np.r_[logsumexp(joint) + np.log(hazard), joint + np.log1p(-hazard)]
        log_run -= logsumexp(log_run)
        mode = int(log_run.argmax())
        if previous - mode > 1:
            # The new MAP run covers the current point, placing the change at
            # the first observation in that run.
            changes.append(index - mode + 1)
        previous = mode
        update = 1 + coefficient * distance
        means = np.vstack((np.zeros(dimensions), means + delta / (kappa + 1)[:, None]))
        precision = np.concatenate((prior, precision - (coefficient / update)[:, None, None]
                                    * projected[:, :, None] * projected[:, None, :]))
        log_det = np.r_[0., log_det + np.log(update)]
    return list(dict.fromkeys(changes))
