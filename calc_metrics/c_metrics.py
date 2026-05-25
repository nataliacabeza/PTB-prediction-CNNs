# libraries

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve



### Function to compute AUC's confidence intervals using booststrap

def bootstrap_auc_ci(y_true, y_pred, n_bootstraps=2000, alpha=0.95):
    bootstrapped_scores = []

    rng = np.random.RandomState(42)

    for i in range(n_bootstraps):

        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = roc_auc_score(y_true[indices], y_pred[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    lower = np.percentile(sorted_scores, ((1-alpha)/2)*100)
    upper = np.percentile(sorted_scores, (alpha + (1-alpha)/2)*100)

    return lower, upper



### **Function to compute sensitivity, specificity, npv and ppv at FPRs**

def metrics_at_fpr(y_true, y_pred, fpr_target):
    fpr, tpr, thr = roc_curve(y_true, y_pred)

    # sort by FPR in ascending order
    order = np.argsort(fpr)
    fpr, tpr, thr = fpr[order], tpr[order], thr[order]

    # limit it in the specific range
    fpr_target = float(np.clip(fpr_target, fpr[0], fpr[-1]))

    # locate segment and do the interpolation
    j = np.searchsorted(fpr, fpr_target)
    if j == 0:
        thr_star = thr[0]
    elif j >= len(fpr):
        thr_star = thr[-1]
    else:
        x0, x1 = fpr[j-1], fpr[j]
        th0, th1 = thr[j-1], thr[j]
        # linear interpolation
        alpha = 0.0 if x1 == x0 else (fpr_target - x0) / (x1 - x0)
        thr_star = th0 + alpha * (th1 - th0)

    # binarize with the interpolated threshold and recalculate the confusion matrix.
    y_hat = (y_pred >= thr_star).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0,1]).ravel()

    sens = tp/(tp+fn) if (tp+fn) else 0.0
    spec = tn/(tn+fp) if (tn+fp) else 0.0
    ppv  = tp/(tp+fp) if (tp+fp) else 0.0
    npv  = tn/(tn+fn) if (tn+fn) else 0.0
    return sens, spec, ppv, npv, thr_star



def evaluate_metrics(y_true, y_pred, split_name = ""):

    # AUC with IC using boostrap
    auc = roc_auc_score(y_true, y_pred)
    ci_lower, ci_upper = bootstrap_auc_ci(y_true, y_pred)

    # finding an optimal threshold for metrics

    prec, rec, thr = precision_recall_curve(y_true, y_pred)
    f1_score_m = 2*prec*rec/(prec + rec + 1e-8)

    best_idx = f1_score_m[:-1].argmax()
    t_st = thr[best_idx]

    y_pred_class = (y_pred >= t_st).astype(int)

    cm = confusion_matrix(y_true, y_pred_class, labels = [0, 1])
    tn, fp, fn, tp = cm.ravel()

    sens = tp/(tp + fn) if (tp + fn) else 0.0
    spec = tn/(tn + fp) if (tn + fp) else 0.0


    sens10, spec10, ppv10, npv10, thr10 = metrics_at_fpr(y_true, y_pred, 0.10)
    sens20, spec20, ppv20, npv20, thr20 = metrics_at_fpr(y_true, y_pred, 0.20)
    sens15, spec15, ppv15, npv15, thr15 = metrics_at_fpr(y_true, y_pred, 0.15)


    print("-------------------------------------------------------------")
    print(f"********************** {split_name} ************************")
    print(f"AUC = {auc:.4f} (95% CI: {ci_lower:.4f}, {ci_upper:.4f})")
    print(f"[F1-óptimo] thr={t_st:.4f} | Sens={sens:.4f} | Spec={spec:.4f}")
    print("=====================================")
    print(f"Sensitivity at 10% FPR: {sens10:.4f}")
    print(f"Specificity at 10% FPR: {spec10:.4f}")
    print(f"PPV at 10% FPR: {ppv10:.4f}")
    print(f"NPV at 10% FPR: {npv10:.4f}")
    print("=====================================")
    print(f"Sensitivity at 20% FPR: {sens20:.4f}")
    print(f"Specificity at 20% FPR: {spec20:.4f}")
    print(f"PPV at 20% FPR: {ppv20:.4f}")
    print(f"NPV at 20% FPR: {npv20:.4f}")
    print("=====================================")
    print(f"Sensitivity at 15% FPR: {sens15:.4f}")
    print(f"Specificity at 15% FPR: {spec15:.4f}")
    print(f"PPV at 15% FPR: {ppv15:.4f}")
    print(f"NPV at 15% FPR: {npv15:.4f}")
    print("-------------------------------------------------------------")

    return {
        "split": split_name,
        "auc": float(auc),
        "auc_ci_low": float(ci_lower),
        "auc_ci_high": float(ci_upper),

        "thr_f1": float(t_st),
        "sens_f1": float(sens),
        "spec_f1": float(spec),
        "tp_f1": int(tp), "fp_f1": int(fp), "tn_f1": int(tn), "fn_f1": int(fn),

        "thr_fpr10": float(thr10),
        "sens_fpr10": float(sens10),
        "spec_fpr10": float(spec10),
        "ppv_fpr10": float(ppv10),
        "npv_fpr10": float(npv10),

        "thr_fpr20": float(thr20),
        "sens_fpr20": float(sens20),
        "spec_fpr20": float(spec20),
        "ppv_fpr20": float(ppv20),
        "npv_fpr20": float(npv20),

        "thr_fpr15": float(thr15),
        "sens_fpr15": float(sens15),
        "spec_fpr15: ": float(spec15),
        "ppv_fpr15": float(ppv15),
        "npv_fpr15": float(npv15),
    }
    
    
