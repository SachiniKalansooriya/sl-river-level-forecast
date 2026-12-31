from pathlib import Path
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, build_features, load_data, split_by_date

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

TRIALS = 15  # how many settings Optuna tries for each model
NUMBERS = [f for f in FEATURES if f != "station"]
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message=".*eval_set.*")  # harmless LightGBM notice


def show_progress(study, trial):
    print(f"  try {trial.number + 1}/{TRIALS}: error {trial.value:.4f} m, best {study.best_value:.4f} m")


def change(part):
    """The models learn how much the level will CHANGE, not the level itself."""
    return part["target"] - part["level_now"]


def tune_lightgbm(train, valid):
    def objective(trial):
        model = LGBMRegressor(
            n_estimators=1500,
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 50, 400, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.01, 10, log=True),
            random_state=42, verbose=-1,
        )
        model.fit(train[FEATURES], change(train),
                  eval_set=[(valid[FEATURES], change(valid))], eval_metric="l1",
                  callbacks=[early_stopping(50, verbose=False)])
        trial.set_user_attr("trees", int(model.best_iteration_))
        return np.abs(change(valid) - model.predict(valid[FEATURES])).mean()

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=TRIALS, callbacks=[show_progress])
    return {**study.best_params, "n_estimators": study.best_trial.user_attrs["trees"]}


def tune_catboost(train, valid):
    def objective(trial):
        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            depth=trial.suggest_int("depth", 4, 8),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
            cat_features=["station"], eval_metric="MAE",
            early_stopping_rounds=50, random_seed=42, verbose=0,
            allow_writing_files=False,
        )
        model.fit(train[FEATURES], change(train), eval_set=(valid[FEATURES], change(valid)))
        trial.set_user_attr("trees", int(model.tree_count_))
        return np.abs(change(valid) - model.predict(valid[FEATURES])).mean()

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=TRIALS, callbacks=[show_progress])
    return {**study.best_params, "iterations": study.best_trial.user_attrs["trees"]}


def scores(name, test, predicted_change):
    error = change(test) - predicted_change
    fast = change(test).abs() > 0.3  # hours when the river changed by more than 0.3 m
    return {"model": name, "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "MAE_fast_change": error[fast].abs().mean()}


df = load_data()
all_scores = []
for hours_ahead in [6, 12]:
    print(f"\n=== {hours_ahead} hours ahead ===")
    train, valid, test = split_by_date(build_features(df, hours_ahead), hours_ahead)

    print("Tuning LightGBM ...")
    lgbm_settings = tune_lightgbm(train, valid)
    print("  best:", lgbm_settings)
    print("Tuning CatBoost ...")
    cat_settings = tune_catboost(train, valid)
    print("  best:", cat_settings)

    # Train again on train + validation with the best settings
    both = pd.concat([train, valid])
    ridge = make_pipeline(StandardScaler(), Ridge()).fit(both[NUMBERS].fillna(0), change(both))
    lgbm = LGBMRegressor(**lgbm_settings, random_state=42, verbose=-1)
    lgbm.fit(both[FEATURES], change(both))
    cat = CatBoostRegressor(**cat_settings, cat_features=["station"], random_seed=42,
                            verbose=0, allow_writing_files=False)
    cat.fit(both[FEATURES], change(both))

    # Final score on the test data, used only here
    p_lgbm = lgbm.predict(test[FEATURES])
    p_cat = cat.predict(test[FEATURES])
    p_both = (p_lgbm + p_cat) / 2
    table = pd.DataFrame([
        scores("No change", test, np.zeros(len(test))),
        scores("Ridge", test, ridge.predict(test[NUMBERS].fillna(0))),
        scores("LightGBM", test, p_lgbm),
        scores("CatBoost", test, p_cat),
        scores("Ensemble", test, p_both),
    ])
    table.insert(0, "hours_ahead", hours_ahead)
    print(table.round(3).to_string(index=False))
    all_scores.append(table)

    # Save the models and the test predictions
    joblib.dump({"lightgbm": lgbm, "catboost": cat,
                 "stations": list(both["station"].cat.categories)},
                MODELS / f"model_{hours_ahead}h.joblib")
    result = test[["time", "station", "level_now", "alert_level_m", "target"]].copy()
    result["predicted"] = result["level_now"] + p_both
    result.to_csv(REPORTS / f"test_predictions_{hours_ahead}h.csv", index=False)

pd.concat(all_scores).round(4).to_csv(REPORTS / "scores.csv", index=False)
print("\nSaved models to models/ and scores to reports/scores.csv")