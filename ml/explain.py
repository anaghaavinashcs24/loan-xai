"""Prediction + explanation service (SHAP, LIME, model-checked what-if scenarios).

Pipeline layout (built in train.py):
    features (FeatureBuilder) -> select (ColumnSelector) -> prep (ColumnTransformer) -> model

SHAP and LIME both explain the model in the *selected feature* space (after
feature engineering, before scaling/encoding), so their outputs are directly
comparable and map to fields that can be shown to the applicant.
"""
from __future__ import annotations

import io
import json
import warnings
from dataclasses import dataclass, field

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402

from . import config, profiles  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keeps the columns chosen by feature selection (fitted list, no learning)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        return pd.DataFrame(X)[list(self.columns)].copy()

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns, dtype=object)


TREE_MODELS = ("DecisionTreeClassifier", "RandomForestClassifier", "XGBClassifier",
               "LGBMClassifier", "CatBoostClassifier", "ExtraTreesClassifier")


@dataclass
class Explanation:
    probability: float
    decision: str                      # "Likely Approved" | "Likely Rejected" | "Needs Further Review"
    shap_base: float
    shap_units: str                    # "probability" or "log-odds"
    shap: list = field(default_factory=list)    # [{feature, value, contribution}]
    lime: list = field(default_factory=list)    # [{feature, rule, weight}]
    lime_intercept: float = 0.0
    lime_local_pred: float = 0.0
    agreement: dict = field(default_factory=dict)
    what_if: list = field(default_factory=list)
    out_of_range: list = field(default_factory=list)
    engineered: dict = field(default_factory=dict)

    def to_dict(self):
        return self.__dict__.copy()


class LoanExplainer:
    def __init__(self, pipeline, metadata: dict, background: pd.DataFrame):
        self.pipe = pipeline
        self.meta = metadata
        self.profile = profiles.get(metadata.get("profile", "general"))
        self.selected = metadata["selected_features"]
        self.cat_features = [c for c in self.selected if c in self.profile.raw_categorical]
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.lo = metadata["thresholds"]["review_low"]
        self.hi = metadata["thresholds"]["review_high"]
        bg = background[self.selected].reset_index(drop=True).copy()
        num = [c for c in self.selected if c not in self.cat_features]
        self.medians = bg[num].median()
        bg[num] = bg[num].fillna(self.medians)        # LIME's sampler cannot handle NaN
        self.background = bg
        self._build_feature_map()
        self._build_shap()
        self._build_lime()

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, key: str = "general"):
        p = profiles.get(key)
        pipe = joblib.load(p.pipeline_path)
        meta = json.loads(p.metadata_path.read_text(encoding="utf-8"))
        bg = joblib.load(p.background_path)
        return cls(pipe, meta, bg)

    # ------------------------------------------------------------- internals
    def _build_feature_map(self):
        """Map each transformed (one-hot/scaled) column back to its source feature."""
        names = list(self.prep.get_feature_names_out())
        self.t_names = names
        self.t_to_src = []
        for n in names:
            src = next((c for c in self.cat_features if n == c or n.startswith(c + "_")), n)
            self.t_to_src.append(src)

    def _model_in(self, X_sel: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prep.transform(X_sel), dtype=float)

    def _build_shap(self):
        import shap

        bg = self.background.sample(min(100, len(self.background)), random_state=config.RANDOM_STATE)
        bg_t = self._model_in(bg)
        kind = type(self.model).__name__
        self.shap_units = "log-odds"
        if kind in TREE_MODELS:
            try:
                self.shap_explainer = shap.TreeExplainer(
                    self.model, data=bg_t, model_output="probability",
                    feature_perturbation="interventional")
                self.shap_units = "probability"
            except Exception:
                self.shap_explainer = shap.TreeExplainer(self.model)
        elif kind == "LogisticRegression":
            self.shap_explainer = shap.LinearExplainer(self.model, bg_t)
        else:
            f = lambda a: self.model.predict_proba(a)[:, 1]  # noqa: E731
            self.shap_explainer = shap.Explainer(f, bg_t)
            self.shap_units = "probability"

    def _shap_values(self, X_t: np.ndarray):
        sv = self.shap_explainer.shap_values(X_t)
        base = self.shap_explainer.expected_value
        if isinstance(sv, list):              # old-style per-class list
            sv, base = sv[1], base[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                      # (n, features, classes)
            sv = sv[:, :, 1]
            base = np.asarray(base).reshape(-1)[-1]
        base = float(np.asarray(base).reshape(-1)[-1])
        return sv, base

    def shap_by_feature(self, X_sel: pd.DataFrame):
        """SHAP values summed back onto the selected (untransformed) features."""
        sv, base = self._shap_values(self._model_in(X_sel))
        out = pd.DataFrame(0.0, index=range(len(X_sel)), columns=self.selected)
        for j, src in enumerate(self.t_to_src):
            out[src] += sv[:, j]
        return out, base

    # LIME needs a purely numeric matrix: categorical columns are integer-coded.
    def _build_lime(self):
        from lime.lime_tabular import LimeTabularExplainer

        self.cat_levels = {c: sorted(self.background[c].dropna().unique().tolist()) for c in self.cat_features}
        enc = self._lime_encode(self.background)
        cat_idx = [self.selected.index(c) for c in self.cat_features]
        self.lime_explainer = LimeTabularExplainer(
            training_data=enc,
            feature_names=self.selected,
            categorical_features=cat_idx,
            categorical_names={self.selected.index(c): self.cat_levels[c] for c in self.cat_features},
            class_names=["Rejected", "Approved"],
            mode="classification",
            discretize_continuous=True,
            random_state=config.RANDOM_STATE,
        )

    def _lime_encode(self, X_sel: pd.DataFrame) -> np.ndarray:
        X = X_sel[self.selected].copy()
        for c in self.cat_features:
            X[c] = X[c].map({v: i for i, v in enumerate(self.cat_levels[c])}).fillna(0)
        return X.astype(float).to_numpy()

    def _lime_decode(self, arr: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(arr, columns=self.selected)
        for c in self.cat_features:
            lv = self.cat_levels[c]
            X[c] = X[c].round().clip(0, len(lv) - 1).astype(int).map(lambda i: lv[i])
        return X

    def _lime_predict(self, arr):
        X = self._lime_decode(np.atleast_2d(arr))
        return self.pipe[2:].predict_proba(X)

    def lime_for_row(self, X_sel_row: pd.DataFrame, num_samples=2000):
        X_sel_row = X_sel_row.copy()
        num = list(self.medians.index)
        X_sel_row[num] = X_sel_row[num].fillna(self.medians)
        exp = self.lime_explainer.explain_instance(
            self._lime_encode(X_sel_row)[0], self._lime_predict,
            num_features=len(self.selected), num_samples=num_samples, labels=(1,))
        rules = dict(exp.as_list(label=1))
        weights = dict(exp.as_map()[1])
        rows = []
        for idx, w in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
            feat = self.selected[idx]
            rule = next((r for r in rules if feat in r), feat)
            rows.append({"feature": feat, "rule": rule, "weight": float(w)})
        return rows, float(exp.intercept[1]), float(np.ravel(exp.local_pred)[0])

    # --------------------------------------------------------------- public
    def decide(self, p: float) -> str:
        if p >= self.hi:
            return "Likely Approved"
        if p <= self.lo:
            return "Likely Rejected"
        return "Needs Further Review"

    def predict_proba_raw(self, raw: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(raw[self.profile.raw_features])[:, 1]

    def out_of_range(self, raw_row: dict, engineered: dict | None = None) -> list:
        """Model inputs (raw columns the model uses directly, and its ratios) outside the training range.

        Raw columns that only feed a ratio are not checked on their own: for the
        home model that is deliberate, because it only ever sees ratios.
        """
        msgs = []
        checks = [(c, r, raw_row.get(c), "raw") for c, r in self.meta["training_ranges"].items()
                  if c in self.selected]
        for c, r in self.meta.get("engineered_ranges", {}).items():
            if engineered is not None and c in self.selected:
                checks.append((c, r, engineered.get(c), "ratio"))
        for c, r, v, kind in checks:
            if v is None or v != v:
                continue
            if v < r["min"] or v > r["max"]:
                msgs.append({"feature": c, "value": float(v), "min": r["min"], "max": r["max"], "kind": kind})
        return msgs

    def what_if(self, raw_row: dict, base_p: float) -> list:
        """Re-score realistic changes to *actionable* inputs and keep the measured effect.

        Only inputs that reach the model (directly or through a ratio it uses) are
        varied, and every number reported is a fresh model prediction.
        """
        used = profiles.used_raw_inputs(self.profile, self.selected)
        results = []
        for feat, val, label in profiles.SCENARIOS[self.profile.key](raw_row, self.meta):
            if feat not in used:
                continue
            r = dict(raw_row)
            r[feat] = val
            p = float(self.predict_proba_raw(pd.DataFrame([r]))[0])
            results.append({"feature": feat, "new_value": _py(val), "label": label,
                            "probability": p, "delta": p - base_p, "decision": self.decide(p)})
        # keep the most helpful option per feature (only if it actually helps)
        best = {}
        for r in results:
            if r["delta"] > 0.02 and (r["feature"] not in best or r["delta"] > best[r["feature"]]["delta"]):
                best[r["feature"]] = r
        return sorted(best.values(), key=lambda r: -r["delta"])

    def explain(self, raw_row: dict, lime_samples=2000) -> Explanation:
        raw = pd.DataFrame([raw_row])[self.profile.raw_features]
        X_eng = self.pipe.named_steps["features"].transform(raw)
        X_sel = self.pipe.named_steps["select"].transform(X_eng)
        p = float(self.pipe[2:].predict_proba(X_sel)[0, 1])

        sv, base = self.shap_by_feature(X_sel)
        shap_rows = [{"feature": f, "value": _py(X_sel.iloc[0][f]), "contribution": float(sv.iloc[0][f])}
                     for f in self.selected]
        shap_rows.sort(key=lambda r: -abs(r["contribution"]))

        lime_rows, intercept, local_pred = self.lime_for_row(X_sel, num_samples=lime_samples)
        agreement = compare_rankings(shap_rows, lime_rows)

        return Explanation(
            probability=p, decision=self.decide(p), shap_base=base, shap_units=self.shap_units,
            shap=shap_rows, lime=lime_rows, lime_intercept=intercept, lime_local_pred=local_pred,
            agreement=agreement, what_if=self.what_if(raw_row, p),
            out_of_range=self.out_of_range(raw_row, {c: _py(X_eng.iloc[0][c]) for c in self.profile.engineered}),
            engineered={c: _py(X_eng.iloc[0][c]) for c in self.profile.engineered},
        )

    def waterfall_png(self, exp: Explanation, labels: dict) -> bytes:
        """Render a real SHAP waterfall plot for one application."""
        import shap

        e = shap.Explanation(
            values=np.array([r["contribution"] for r in exp.shap]),
            base_values=exp.shap_base,
            data=np.array([_display(r["value"]) for r in exp.shap], dtype=object),
            feature_names=[labels.get(r["feature"], r["feature"]) for r in exp.shap],
        )
        plt.figure()
        shap.plots.waterfall(e, max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 4.8)
        fig.text(0.01, 0.01, f"SHAP values in {exp.shap_units} units; positive = towards approval",
                 fontsize=8, color="#555")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()


def compare_rankings(shap_rows, lime_rows, k=3) -> dict:
    s_top = [r["feature"] for r in shap_rows[:k]]
    l_top = [r["feature"] for r in lime_rows[:k]]
    s_map = {r["feature"]: r["contribution"] for r in shap_rows}
    l_map = {r["feature"]: r["weight"] for r in lime_rows}
    common = [f for f in s_map if f in l_map]
    sign = np.mean([np.sign(s_map[f]) == np.sign(l_map[f]) for f in common
                    if abs(s_map[f]) > 1e-6 and abs(l_map[f]) > 1e-6] or [1.0])
    from scipy.stats import spearmanr
    rho = spearmanr([abs(s_map[f]) for f in common], [abs(l_map[f]) for f in common]).statistic if len(common) > 2 else float("nan")
    return {
        "top_feature_match": bool(s_top and l_top and s_top[0] == l_top[0]),
        f"top{k}_overlap": len(set(s_top) & set(l_top)) / k,
        "sign_agreement": float(sign),
        "rank_correlation": None if rho != rho else float(rho),
        "shap_top": s_top, "lime_top": l_top,
    }


def _py(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _display(v):
    if isinstance(v, float):
        return round(v, 2) if abs(v) < 1000 else int(v)
    return v
