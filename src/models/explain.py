from __future__ import annotations

from typing import Any

import numpy as np

try:
    import shap
except Exception:
    shap = None


def export_global_shap(model: Any, X_background: np.ndarray, feature_names: list[str], out_dir) -> None:
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if shap is None:
        return
    bg = X_background
    if len(bg) > 200:
        rng = np.random.default_rng(42)
        bg = bg[rng.choice(len(bg), size=200, replace=False)]
    explainer = None
    name = type(model).__name__.lower()
    try:
        if any(k in name for k in ("xgb", "lgbm", "catboost", "forest", "tree", "boost", "extra")):
            explainer = shap.TreeExplainer(model)
        else:
            predict_fn = (
                (lambda X: model.predict_proba(X)[:, 1])
                if hasattr(model, "predict_proba")
                else (lambda X: model.predict(X))
            )
            explainer = shap.Explainer(predict_fn, bg)
        sample = X_background
        if len(sample) > 300:
            rng = np.random.default_rng(0)
            sample = sample[rng.choice(len(sample), size=300, replace=False)]
        sv = explainer(sample)
        values = np.asarray(sv.values)
        if values.ndim == 3:
            values = values[:, :, 1]
        mean_abs = np.mean(np.abs(values), axis=0)
        n = min(len(feature_names), len(mean_abs))
        order = np.argsort(mean_abs[:n])[::-1]
        rows = [
            {"feature": feature_names[i], "mean_abs_shap": float(mean_abs[i])}
            for i in order[:25]
        ]
        import json

        (out_dir / "global_shap_importance.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            top = rows[:15]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh([r["feature"] for r in reversed(top)], [r["mean_abs_shap"] for r in reversed(top)], color="#0D9488")
            ax.set_title("Global SHAP mean absolute importance")
            ax.set_xlabel("Mean |SHAP|")
            fig.tight_layout()
            fig.savefig(out_dir / "global_shap_importance.png", dpi=140)
            plt.close(fig)
        except Exception:
            pass
    except Exception as exc:
        print(f"export_global_shap failed: {exc}")


class ShapExplainer:
    def __init__(self, model: Any, background: np.ndarray, feature_names: list[str], max_bg: int = 100):
        self.model = model
        self.feature_names = feature_names
        self.available = shap is not None
        self.explainer = None
        if not self.available:
            return
        bg = background
        if len(bg) > max_bg:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(bg), size=max_bg, replace=False)
            bg = bg[idx]
        self.explainer = self._build_explainer(model, bg)

    def _build_explainer(self, model: Any, bg: np.ndarray):
        name = type(model).__name__.lower()
        if any(k in name for k in ("xgb", "catboost", "forest", "tree", "boost")):
            try:
                return shap.TreeExplainer(model)
            except Exception:
                pass
        predict_fn = None
        if hasattr(model, "predict_proba"):
            predict_fn = lambda X: model.predict_proba(X)[:, 1]
        else:
            predict_fn = lambda X: model.predict(X)
        return shap.Explainer(predict_fn, bg)

    def local_drivers(self, x_row: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if x_row.ndim == 1:
            x = x_row.reshape(1, -1)
        else:
            x = x_row

        if not self.available or self.explainer is None:
            return self._fallback_drivers(x[0], top_k)

        try:
            sv = self.explainer(x)
            values = np.asarray(sv.values)
            if values.ndim == 3:
                values = values[:, :, 1]
            values = values[0]
            if values.shape[0] != len(self.feature_names):
                values = values.reshape(-1)[: len(self.feature_names)]
        except Exception:
            return self._fallback_drivers(x[0], top_k)

        pairs = list(zip(self.feature_names, values.tolist()))
        pairs.sort(key=lambda t: abs(float(t[1])), reverse=True)
        out = []
        for name, val in pairs[:top_k]:
            v = float(val)
            out.append(
                {
                    "feature": str(name),
                    "shap_value": round(v, 4),
                    "direction": "increases risk" if v > 0 else "decreases risk",
                    "note": f"SHAP contribution {v:+.4f}",
                }
            )
        return out

    def _fallback_drivers(self, x_row: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        if hasattr(self.model, "feature_importances_"):
            imp = np.asarray(self.model.feature_importances_, dtype=float)
            pairs = list(zip(self.feature_names, (imp * np.abs(x_row)).tolist()))
        elif hasattr(self.model, "coef_"):
            coef = np.asarray(self.model.coef_, dtype=float).reshape(-1)
            pairs = list(zip(self.feature_names, (coef * x_row).tolist()))
        else:
            pairs = [(self.feature_names[i], float(x_row[i])) for i in range(min(len(self.feature_names), len(x_row)))]
        pairs.sort(key=lambda t: abs(float(t[1])), reverse=True)
        out = []
        for name, val in pairs[:top_k]:
            v = float(val)
            out.append(
                {
                    "feature": str(name),
                    "shap_value": round(v, 4),
                    "direction": "increases risk" if v > 0 else "decreases risk",
                    "note": "Approximate driver (SHAP unavailable or failed)",
                }
            )
        return out
