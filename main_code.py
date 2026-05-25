#libraries
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.utils import to_categorical
from keras.applications import EfficientNetB4
from keras.layers import GlobalAveragePooling2D, Dropout, Dense, Input
from keras.models import Model
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import pandas as pd
from pathlib import Path
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils import resample
import random
from calc_metrics.c_metrics import bootstrap_auc_ci, metrics_at_fpr, evaluate_metrics
from model_functions.model_f import build_model
from model_functions.hyper_search import make_dataset_from_df, train_one_fold, hyperparam_search, refit_on_trainval, evaluate_on_test
import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # to select one gpu

## seeds for reproducibility
np.random.seed(42)
random.seed(42)
tf.keras.utils.set_random_seed(42)


# to list gpu devices
print(tf.config.list_physical_devices('GPU'))

# to use gpu and to select which one
# in this case we are using gpu number 2, you can change the number
gpus = tf.config.list_physical_devices('GPU')
tf.config.set_visible_devices(gpus[0], 'GPU')

# data from excel (you should change it)
excel_path = "TL_CNNs/final_patient_data.xlsx" # <- adjust this with the correct path!

# path to uncompressed imgs
unc_img_path = "TL_CNNs/resized/unc/imgs" # <- adjust this with the correct path!

# read excel
df = pd.read_excel(excel_path, engine= 'openpyxl')

# create columns with full file path and file name (we are adding these columns to the dataframe)
unc_img_path = Path(unc_img_path)
df["full_file_path"] = df["file_path"].astype(str) + ".png"
df["full_file_path"] = df["full_file_path"].apply(lambda x: str(unc_img_path / x))
df["file_name"] = df["file_path"].astype(str) + ".png"

df.groupby("ptb_<37w")["patient_id"].nunique() # number of patients with ptb and normal

# unique patients and their label
patients = df.groupby("patient_id")["ptb_<37w"].first().reset_index()
X_patients = patients["patient_id"]
y_patients = patients["ptb_<37w"]

# train - test partition based on patients

train_pat, test_pat, y_train_pat, y_test_pat = train_test_split(
    X_patients, y_patients,
    test_size=0.30, random_state=42, stratify=y_patients
)

trainval_df = df[df["patient_id"].isin(train_pat)].reset_index(drop=True)
test_df = df[df["patient_id"].isin(test_pat)].reset_index(drop=True)

nfolds = 5 # number of folds for hyperparam search

# Hyperparam search
best, df_folds, df_summary = hyperparam_search(trainval_df, n_folds=5) # we are conduncting hyperparam search

# best hyperparms
best_lr  = float(best["lr"])
best_bs  = int(best["batch_size"])
best_ep  = int(best["median_epochs"]) 

print(f"\nRefit with optimal hyperparameters: LR={best_lr}, BS={best_bs}, Epochs={best_ep}")
final_model, hist_refit, refit_info = refit_on_trainval(trainval_df, best_lr, best_bs, best_ep)

# to plot the loss function through the epochs
history = hist_refit.history

plt.figure(figsize=(7,5))
plt.plot(history["loss"], label="Train loss")
plt.plot(history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss function")
plt.legend()
plt.grid(True)
plt.show()

# test
metrics_test = evaluate_on_test(final_model, test_df, best_bs)
print("\nMetrics in TEST:", metrics_test)

# to save the model
final_model.save("ef4_baseline_unc_finalmodel1.keras")


