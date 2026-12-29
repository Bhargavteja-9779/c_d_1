"""Point and quantile base forecasters. Trained on the training period only."""
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def fit_predict(kind, X, y, train_mask, cfg, seed=0, quantile=None):
    Xv = X.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    ok = ~np.isnan(Xv).any(axis=1)
    tr = train_mask & ok & ~np.isnan(yv)
    pred = np.full(len(yv), np.nan)
    if kind in ("lgbm", "lgbm_quantile"):
        params = dict(cfg["lgbm"], random_state=seed, n_jobs=1, verbosity=-1, deterministic=True,
                      force_row_wise=True)
        if quantile is not None:
            params.update(objective="quantile", alpha=quantile)
        model = lgb.LGBMRegressor(**params).fit(Xv[tr], yv[tr])
        pred[ok] = model.predict(Xv[ok])
    else:
        sc = StandardScaler().fit(Xv[tr])
        if kind == "ridge":
            model = Ridge(alpha=1.0)
        elif kind == "mlp":
            model = MLPRegressor(hidden_layer_sizes=(64, 32), batch_size=256, max_iter=60,
                                 early_stopping=False, random_state=seed)
        else:
            raise ValueError(kind)
        model.fit(sc.transform(Xv[tr]), yv[tr])
        pred[ok] = model.predict(sc.transform(Xv[ok]))
    return pred
