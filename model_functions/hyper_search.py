#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                                      Libraries
#-------------------------------------------------------------------------------------------------------------------------------------------------------------

import tensorflow as tf
from model_functions.model_f import build_model
from tensorflow import keras
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
import pandas as pd
from keras.optimizers import Adam
from calc_metrics.c_metrics import bootstrap_auc_ci, metrics_at_fpr, evaluate_metrics
from sklearn.model_selection import StratifiedGroupKFold

#############################################################################################

#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                                  To make dataset from df
#-------------------------------------------------------------------------------------------------------------------------------------------------------------


def make_dataset_from_df(df, x_col, y_col, img_size=(256, 280), batch_size=8, shuffle=False):

    paths  = df[x_col].astype(str).to_numpy()
    labels = df[y_col].to_numpy().astype("int32")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load_img(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_image(img_bytes, channels=1, expand_animations=False)
        img = tf.image.grayscale_to_rgb(img)
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32)

        # standarization per image
        mean, var = tf.nn.moments(img, axes=[0,1,2])
        std = tf.sqrt(var) + 1e-8
        img = (img - mean) / std
        return img, label


    ds = ds.map(_load_img, num_parallel_calls=1, deterministic=True)

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=42, reshuffle_each_iteration=False)

    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(1)


    opts = tf.data.Options()
    opts.experimental_deterministic = True
    ds = ds.with_options(opts)

    return ds


#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                                       Training
#-------------------------------------------------------------------------------------------------------------------------------------------------------------


grid_LR = [1e-3, 3e-3, 1e-4, 1e-5]
grid_BS = [4, 8, 12, 16]
IMG_WIDTH = 256
IMG_HEIGHT = 280
MAX_EPOCHS = 30
PATIENCE_ES = 8
MIN_LR = 1e-6

def train_one_fold(train_df_fold, val_df_fold, lr, batch_size_t):

    train_ds = make_dataset_from_df(train_df_fold, x_col = "full_file_path", y_col = "ptb_<37w", img_size=(IMG_WIDTH, IMG_HEIGHT), batch_size= batch_size_t, shuffle=True)
    val_ds = make_dataset_from_df(val_df_fold, x_col = "full_file_path", y_col = "ptb_<37w", img_size=(IMG_WIDTH, IMG_HEIGHT), batch_size= batch_size_t, shuffle=False)

    model, base_model = build_model()

    metrics_m = [tf.keras.metrics.AUC(name = 'auc'), 'accuracy']

    model.compile(optimizer = Adam(learning_rate= lr), loss = 'binary_crossentropy', metrics = metrics_m)

    es = EarlyStopping(monitor = 'val_loss', patience = PATIENCE_ES, restore_best_weights = True)
    reduce_lr = ReduceLROnPlateau(monitor = 'val_loss', factor = 0.3, patience = 2, min_lr = MIN_LR)


    # Training for feature extraction

    hist = model.fit(
        train_ds,
        epochs = MAX_EPOCHS,
        validation_data = val_ds,
        callbacks = [es, reduce_lr],
        verbose = 0

    )

    # performance metrics in validation set for hyperparameter selection

    y_val_true = val_df_fold["ptb_<37w"].astype(int).to_numpy()
    y_val_pred = model.predict(val_ds, verbose = 0).ravel()

    metrics_val = evaluate_metrics(y_val_true, y_val_pred, split_name= "VAL")

    # saving how many epochs the model was trained (for es)
    trained_epochs = len(hist.history["loss"])

    return metrics_val, trained_epochs
    



#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                                  Hyperparameter search
#-------------------------------------------------------------------------------------------------------------------------------------------------------------


def hyperparam_search(trainval_df, n_folds = 5):

    groups = trainval_df["patient_id"].to_numpy()
    y_all = trainval_df["ptb_<37w"].to_numpy()

    skf = StratifiedGroupKFold(n_splits = n_folds, shuffle=True, random_state=42)

    results = [] # it saves lr, bs, fold, val_auc, trained_epochs

    for lr in grid_LR:

        for bs in grid_BS:

            for fold, (tr_idx, val_idx) in enumerate(skf.split(trainval_df, y_all, groups), start = 1):

                print(f"[HP-search] LR = {lr} | BS = {bs} | Fold = {fold}/{n_folds}")

                train_df_fold = trainval_df.iloc[tr_idx].reset_index(drop = True)
                val_df_fold = trainval_df.iloc[val_idx].reset_index(drop = False)

                metrics_val, trained_epochs = train_one_fold(train_df_fold, val_df_fold, lr, bs)

                results.append({
                    "lr":lr,
                    "batch_size": bs,
                    "fold": fold,
                    "val_auc": metrics_val["auc"],
                    "trained_epochs": trained_epochs
                })

    df_res = pd.DataFrame(results)

    # add them by lr and bs

    agg = (df_res
           .groupby(["lr","batch_size"], as_index=False)
           .agg(mean_val_auc=("val_auc","mean"),
                std_val_auc =("val_auc","std"),
                median_epochs=("trained_epochs","median")))

    # We choose the best one by AUC (if there is a tie, we prefer smaller LR and then smaller BS).

    agg = agg.sort_values(["mean_val_auc","lr","batch_size"], ascending=[False, True, True]).reset_index(drop=True)
    best = agg.iloc[0].to_dict()
    print("\nBest hyperparameters (CV):", best)
    return best, df_res, agg


#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                              Refit with the nest hyperparameters
#-------------------------------------------------------------------------------------------------------------------------------------------------------------

# train with best hyperparams

def refit_on_trainval(trainval_df, lr, batch_size, max_epochs, val_frac = 0.10, seed = 42):

    groups = trainval_df["patient_id"].to_numpy()
    y_all  = trainval_df["ptb_<37w"].to_numpy()

    # n_splits ≈ 1/val_frac (e.g.., 0.15 -> 6-7 splits => ~15% val)
    n_splits = max(2, int(round(1.0 / max(1e-6, val_frac))))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # the first sploit is tajke n for internal partition
    tr_idx, val_idx = next(sgkf.split(trainval_df, y_all, groups))
    tr_df = trainval_df.iloc[tr_idx].reset_index(drop=True)
    vl_df = trainval_df.iloc[val_idx].reset_index(drop=True)

    # --- datasets ---
    train_ds = make_dataset_from_df(tr_df, x_col="full_file_path", y_col="ptb_<37w",
                                    img_size=(IMG_WIDTH, IMG_HEIGHT), batch_size=batch_size, shuffle=True)
    val_ds   = make_dataset_from_df(vl_df, x_col="full_file_path", y_col="ptb_<37w",
                                    img_size=(IMG_WIDTH, IMG_HEIGHT), batch_size=batch_size, shuffle=False)

    # --- model (only feature extraction) ---
    model, base = build_model()
    base.trainable = False
    metrics_m = [tf.keras.metrics.AUC(name='auc'), 'accuracy']
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='binary_crossentropy', metrics=metrics_m)

    # --- callback for internal validation ---
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE_ES, restore_best_weights=True)
    rlrop = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=MIN_LR)

    hist = model.fit(
        train_ds,
        epochs=int(max_epochs),
        validation_data=val_ds,
        callbacks=[es, rlrop],
        verbose=1,
        shuffle = False,
    )

    #
    y_train_true = tr_df["ptb_<37w"].astype(int).to_numpy()
    train_ds_eval = make_dataset_from_df(tr_df, "full_file_path", "ptb_<37w",
                                     img_size=(IMG_WIDTH, IMG_HEIGHT),
                                     batch_size=batch_size, shuffle=False)
    y_train_pred = model.predict(train_ds_eval, verbose=0).ravel()
    metrics_train_internal = evaluate_metrics(y_train_true, y_train_pred, split_name="REFIT_TRAIN")

    y_val_true = vl_df["ptb_<37w"].astype(int).to_numpy()
    y_val_pred = model.predict(val_ds, verbose=0).ravel()
    metrics_val_internal = evaluate_metrics(y_val_true, y_val_pred, split_name="REFIT_INTERNAL_VAL")

    return model, hist, {"val_split_frac_aprox": 1.0/n_splits, "metrics_train": metrics_train_internal, "metrics_val_internal": metrics_val_internal}

#-------------------------------------------------------------------------------------------------------------------------------------------------------------
#                                                            Function to evaluate in test data
#-------------------------------------------------------------------------------------------------------------------------------------------------------------

def evaluate_on_test(model, test_df, batch_size):

    test_ds = make_dataset_from_df(test_df, x_col="full_file_path", y_col="ptb_<37w",
                                   img_size=(IMG_WIDTH, IMG_HEIGHT), batch_size=batch_size, shuffle=False)

    y_test_true = test_df["ptb_<37w"].astype(int).to_numpy()
    y_test_pred = model.predict(test_ds, verbose=0).ravel()

    metrics_test = evaluate_metrics(y_test_true, y_test_pred, split_name="TEST")

    return metrics_test