"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
import pandas as pd
import numpy as np

def impute_nan_with_mean(X):
    y = pd.DataFrame(X, dtype=float)
    for col in y.columns:
        mean = y[col].mean()          # ignores NaN
        if pd.isna(mean):             # entire column is NaN
            mean = 0.0
        y[col] = y[col].fillna(mean)  # save the result
    return y.to_numpy()

# Step 2 - compute_iqr_bounds
import numpy as np
import pandas as pd
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    X = np.array(X, dtype = float)
    q1,q3 = np.percentile(X,[25,75],axis = 0)
    iqr = q3- q1
    lower = q1 - k*iqr
    upper = q3 + k*iqr
    return (lower,upper)

# Step 3 - clip_columns
import numpy as np
import pandas as pd
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    y = np.array(X, dtype = float)
    return np.clip(y,lower,upper)

# Step 4 - make_ratio_feature
import numpy as np
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    numerator = np.array(numerator, dtype =float)
    denominator = np.array(denominator, dtype =float)
    return numerator/(denominator + eps)

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    return np.column_stack([X,col])

# Step 6 - one_hot_encode
import pandas as pd
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    return pd.get_dummies(labels,dtype = float).to_numpy()

# Step 7 - fit_standardizer
import numpy as np

def fit_standardizer(X):
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std

# Step 8 - apply_standardizer
import numpy as np
import pandas as pd
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    X = np.array(X)
    mean = np.array(mean)
    std = np.array(std)
    return (X - mean) / std

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    X = np.array(X)
    o = np.ones((X.shape[0]))
    return np.column_stack([o,X])

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    return np.random.RandomState(seed).permutation(n_samples)

# Step 11 - partition_indices
import numpy as np
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    i = np.ravel(indices)
    l = len(indices)
    lt = int(np.floor(l * train_ratio))
    lv = int(np.floor(l * val_ratio))
    train_idx = i[:lt]
    val_idx = i[lt : lt+lv]
    test_idx = i[lv+lt:]
    return train_idx,val_idx,test_idx

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X = np.array(X)
    y = np.array(y)
    idx = np.array(indices)
    return X[idx],y[idx]

# Step 13 - ols_fit
import numpy as np

def ols_fit(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.lstsq(X, y, rcond=None)[0]

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    return X @ theta

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    t = y_true - y_pred
    l = abs(t)
    return l.mean()

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    t = y_true - y_pred
    return np.sqrt(np.mean(t**2))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true-y_true.mean())**2)
    if ss_tot == 0.0:
        return 0.0
    return float(1 - (ss_res/ss_tot))

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    r = y_true - y_pred
    mean = np.mean(r)
    std = np.std(r)
    median = np.median(np.abs(r))
    return {
        "mean" : mean,
        "std" : std,
        "median_abs" : median
    }

# Step 19 - prepare_cleaned_features
import numpy as np
import pandas as pd
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X = np.asarray(X, dtype = float)
    X[~np.isfinite(X)] = np.nan             # treat ±inf as missing
    X[:, np.isnan(X).all(axis=0)] = 0.0
    X_imp = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(X_imp,k=iqr_k)
    return clip_columns(X_imp,lower,upper)

# Step 20 - assemble_feature_matrix
import numpy as np
import pandas as pd
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    X_num = np.array(X_num, dtype=float)
    ratio = make_ratio_feature(X_num[:,ratio_num_idx],X_num[:,ratio_den_idx])
    X_t = append_column(X_num,ratio)
    if cat_labels is not None:
        X_t = np.hstack([X_t,one_hot_encode(cat_labels)])
    return X_t

# Step 21 - make_train_val_test
import numpy as np
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    """Shuffle and split X, y into train, validation and test sets."""
    X = np.asarray(X)
    y = np.asarray(y)

    indices = make_shuffled_indices(X.shape[0], seed)
    train_idx, val_idx, test_idx = partition_indices(indices, train_ratio, val_ratio)

    X_train, y_train = subset_xy(X, y, train_idx)
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    """Standardize every X split using train statistics, then add a bias column.

    Args:
        splits: dict with X_train, y_train, X_val, y_val, X_test, y_test.

    Returns:
        (std_splits, mean, std), where mean and std have shape (F,).
    """
    mean, std = fit_standardizer(splits["X_train"])

    std_splits = dict(splits)  # y_* carried over unchanged; input not modified
    for key in ("X_train", "X_val", "X_test"):
        X_std = apply_standardizer(splits[key], mean, std)
        std_splits[key] = add_bias_column(X_std)

    return std_splits, mean, std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true,y_pred)
    rmse = root_mean_squared_error(y_true,y_pred)
    r2 = r_squared(y_true,y_pred)
    rs = residual_summary(y_true,y_pred)
    return {
        "mae" : mae,
        "rmse" : rmse,
        "r2" : r2,
        "residual_summary" : rs
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None,
                         train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    """Clean, featurize, split, standardize, fit OLS and evaluate."""
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)
    X_feat = assemble_feature_matrix(X_clean, ratio_num_idx, ratio_den_idx,
                                     cat_labels=cat_labels)

    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)
    std_splits, _, _ = standardize_and_add_bias(splits)

    theta = np.linalg.lstsq(std_splits["X_train"], std_splits["y_train"], rcond=None)[0]

    y_val_pred = ols_predict(std_splits["X_val"], theta)
    y_test_pred = ols_predict(std_splits["X_test"], theta)

    return {
        "theta": theta,
        "y_test": std_splits["y_test"],
        "y_test_pred": y_test_pred,
        "test_metrics": evaluate_predictions(std_splits["y_test"], y_test_pred),
        "val_metrics": evaluate_predictions(std_splits["y_val"], y_val_pred),
    }

