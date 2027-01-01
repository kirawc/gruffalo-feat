import numpy as np
import pandas as pd


def align_to_tr(
    feature_df,
    t_tr,
    time_col="time_sec",
    feature_cols=None,
):

    feature_df = (
        feature_df
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    if feature_cols is None:

        feature_cols = [
            column
            for column in feature_df.columns
            if column != time_col
        ]

    output = pd.DataFrame({
        "TR": np.arange(len(t_tr)),
        "time_sec": t_tr,
    })

    for column in feature_cols:

        output[column] = np.interp(
            t_tr,
            feature_df[time_col].to_numpy(),
            feature_df[column].to_numpy(),
            left=0,
            right=0,
        )

    return output