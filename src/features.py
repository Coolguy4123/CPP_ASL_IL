import numpy as np

HORIZON = 5   # rows ahead for the future targets, ~1 s at 5 Hz


def add_future_targets(df, horizon=HORIZON):
    """
    Adds heading, future_speed and future_heading_change to a time-sorted df.

    heading               : cumulative integral of yaw_rate_rps * dt (starts at 0)
    future_speed          : speed_mps `horizon` rows later
    future_heading_change : heading `horizon` rows later minus heading now

    Both future targets are NaN where t + horizon runs past the end of the data
    or into another block_id (a time gap), so they never span a gap.
    """
    df = df.copy()
    df["heading"] = (df["yaw_rate_rps"] * df["dt"]).cumsum()

    same_block = df["block_id"].shift(-horizon) == df["block_id"]   # False past the end too
    df["future_speed"] = df["speed_mps"].shift(-horizon).where(same_block, np.nan)
    df["future_heading_change"] = (df["heading"].shift(-horizon) - df["heading"]).where(same_block, np.nan)
    return df
