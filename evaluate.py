"""
Per-step results of the action-chunk model, pooled over the blocked cross-validation folds,
with block-bootstrap 95% intervals.  Run cv.py first (seeds 0, 1, 2 and baselines).

  python evaluate.py

How the stop threshold is handled
  Tuning a threshold on each fold's validation block was unstable (the validation blocks contain very
  different numbers of stops). Instead the stop score is judged at a FIXED FALSE-ALARM RATE on the pooled
  out-of-fold predictions: the threshold is the score that only a given share of the "move" samples
  exceed, and we report how many real stops are caught (recall) at that point. The speed rule can only
  give yes/no, so the model is also compared with it at the speed rule's own false-alarm rate.
"""
import numpy as np
import pandas as pd

from src.dataset import load_table
from src.metrics import average_precision

SEEDS = [0, 1, 2]
HORIZON = 5
STEPS = [f"+{0.2 * h:.1f}s" for h in range(HORIZON)]
FAR = 0.05                 # false-alarm rate for the pooled threshold: 5% of the "move" samples
BLOCK = 50                 # bootstrap blocks of 50 consecutive frames (about 10 s)
N_BOOT = 300


def load():
    table = load_table()
    move, steer = table["move_stop"].to_numpy(), table["steering"].to_numpy()

    seeds = [np.load(f"results/cv_chunk_seed{s}.npz") for s in SEEDS]
    base = np.load("results/cv_baselines.npz")
    rows = seeds[0]["rows"]
    assert all((s["rows"] == rows).all() for s in seeds) and (base["rows"] == rows).all()

    idx = rows[:, None] + np.arange(HORIZON)             # the frames each sample is about
    return {
        "rows": rows,
        "move": move[idx], "steer": steer[idx],                              # truth, (N, horizon)
        "stop_prob": np.stack([s["stop_prob"] for s in seeds]),              # model, (seeds, N, horizon)
        "steer_pred": np.stack([s["steer"] for s in seeds]),
        "speed_stop": base["speed_stop"], "turn_steer": base["turn_steer"],  # baselines, (N, horizon)
    }


def threshold_at_far(score, stop_true, far=FAR):
    """The score that only `far` of the move samples exceed."""
    return np.quantile(score[stop_true == 0], 1 - far)


def recall_at(score, stop_true, far):
    thr = threshold_at_far(score, stop_true, far)
    return float((score[stop_true == 1] > thr).mean())


def compute(d, sel):
    """Every number of the tables, for the samples `sel`. Each value is a vector with one entry per step."""
    out = {k: np.full(HORIZON, np.nan) for k in [
        "rule_recall", "rule_far", "rule_prauc", "model_recall_matched", "model_recall_far", "model_prauc",
        "new_recall_far", "new_prauc", "mae_zero", "mae_turn", "mae_model", "mae_delta"]}

    for h in range(HORIZON):
        stop_true = 1 - d["move"][sel, h].astype(int)
        moving = stop_true == 0
        rule = d["speed_stop"][sel, h]
        steer = d["steer"][sel, h]

        # steering, on the steps where the vehicle is moving
        if moving.any():
            out["mae_zero"][h] = np.abs(steer[moving]).mean()
            out["mae_turn"][h] = np.abs(d["turn_steer"][sel, h][moving] - steer[moving]).mean()
            out["mae_model"][h] = np.mean([np.abs(p[sel, h][moving] - steer[moving]).mean() for p in d["steer_pred"]])
            out["mae_delta"][h] = out["mae_model"][h] - out["mae_turn"][h]

        # stop detection, needs both kinds of samples
        if stop_true.sum() == 0 or moving.sum() == 0:
            continue
        out["rule_recall"][h] = rule[stop_true == 1].mean()
        out["rule_far"][h] = rule[stop_true == 0].mean()
        out["rule_prauc"][h] = average_precision(stop_true, rule)
        scores = [p[sel, h] for p in d["stop_prob"]]
        out["model_prauc"][h] = np.mean([average_precision(stop_true, s) for s in scores])
        out["model_recall_far"][h] = np.mean([recall_at(s, stop_true, FAR) for s in scores])
        out["model_recall_matched"][h] = np.mean([recall_at(s, stop_true, max(out["rule_far"][h], 1e-3)) for s in scores])

        # stops that are still ahead: the vehicle is moving now (the speed rule says "move").
        # Here the speed rule catches nothing by definition, so only the model can score.
        now_moving = rule == 0
        new_stop = stop_true[now_moving]
        if new_stop.sum() >= 3 and (new_stop == 0).sum() >= 3:
            sub = [s[now_moving] for s in scores]
            out["new_recall_far"][h] = np.mean([recall_at(s, new_stop, FAR) for s in sub])
            out["new_prauc"][h] = np.mean([average_precision(new_stop, s) for s in sub])
    return out


def bootstrap(d):
    """Block bootstrap: resample blocks of consecutive frames and recompute every number."""
    rng = np.random.default_rng(0)
    block = d["rows"] // BLOCK
    groups = [np.where(block == b)[0] for b in np.unique(block)]
    runs = []
    for _ in range(N_BOOT):
        sel = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        runs.append(compute(d, sel))
    return {k: np.array([r[k] for r in runs]) for k in runs[0]}        # each (N_BOOT, horizon)


def cell(value, boot_col, digits):
    if np.isnan(value):
        return "-"
    lo, hi = np.nanpercentile(boot_col, [2.5, 97.5])
    return f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def make_table(rows, point, boot):
    """rows: (label, key, number of decimals)."""
    return pd.DataFrame({
        label: [cell(point[key][h], boot[key][:, h], digits) for h in range(HORIZON)] for label, key, digits in rows
    }, index=STEPS).T


if __name__ == "__main__":
    d = load()
    N = len(d["rows"])
    all_samples = np.arange(N)
    point = compute(d, all_samples)
    boot = bootstrap(d)

    stops = (1 - d["move"]).sum(0).astype(int)
    print(f"\n{N} out-of-fold samples, stop samples per step: {stops.tolist()}")
    print(f"intervals: 95%, block bootstrap ({N_BOOT} resamples of {BLOCK}-frame blocks); model = average over {len(SEEDS)} seeds")

    # the pooled threshold a deployment would use: the model's stop probability that only 5% of "move" samples exceed
    thr = [np.mean([threshold_at_far(p[:, h], 1 - d["move"][:, h].astype(int)) for p in d["stop_prob"]])
           for h in range(HORIZON)]
    print(f"pooled stop threshold at {FAR:.0%} false alarms, per step: {np.round(thr, 2).tolist()}")

    stop_table = make_table([
        ("speed rule: recall (stops caught)", "rule_recall", 2),
        ("speed rule: false-alarm rate", "rule_far", 2),
        ("MODEL: recall at the speed rule's false-alarm rate", "model_recall_matched", 2),
        (f"MODEL: recall at {FAR:.0%} false alarms", "model_recall_far", 2),
        ("speed rule: PR-AUC", "rule_prauc", 2),
        ("MODEL: PR-AUC", "model_prauc", 2),
    ], point, boot)

    # only the samples where the vehicle is still moving now: stops that are still AHEAD
    new_table = make_table([
        (f"MODEL: recall at {FAR:.0%} false alarms (speed rule: 0 by definition)", "new_recall_far", 2),
        ("MODEL: PR-AUC", "new_prauc", 2),
    ], point, boot)

    steer_table = make_table([
        ("predict-zero steering: MAE", "mae_zero", 3),
        ("current-turn steering: MAE", "mae_turn", 3),
        ("MODEL: MAE", "mae_model", 3),
        ("MODEL minus current-turn (below 0 = model better)", "mae_delta", 4),
    ], point, boot)

    pd.set_option("display.width", 250, "display.max_columns", 10, "display.max_colwidth", 60)
    print("\nSTOP DETECTION, per future step\n")
    print(stop_table.to_string())
    rule_now_moving = d["speed_stop"] == 0
    new_counts = [int(((1 - d["move"][:, h]) * rule_now_moving[:, h]).sum()) for h in range(HORIZON)]
    print(f"\nSTOPS STILL AHEAD (samples where the vehicle is moving now; {int(rule_now_moving[:, 0].sum())} such samples)")
    print(f"stops among them per step: {new_counts}\n")
    print(new_table.to_string())
    print("\nSTEERING ERROR (mean absolute error on moving steps), per future step\n")
    print(steer_table.to_string())

    # how much do the 3 seeds differ from each other?
    seed_recall = [[compute({**d, "stop_prob": d["stop_prob"][s:s + 1], "steer_pred": d["steer_pred"][s:s + 1]},
                            all_samples)[k] for k in ("model_recall_far", "mae_model")] for s in range(len(SEEDS))]
    seed_recall = np.array(seed_recall)                         # (seeds, 2, horizon)
    print("\nstandard deviation between the seeds:")
    print("  recall at 5% false alarms:", np.round(seed_recall[:, 0].std(0), 3).tolist())
    print("  steering MAE:             ", np.round(seed_recall[:, 1].std(0), 4).tolist())

    stop_table.to_csv("results/chunk_stop.csv")
    new_table.to_csv("results/chunk_stop_ahead.csv")
    steer_table.to_csv("results/chunk_steering.csv")
