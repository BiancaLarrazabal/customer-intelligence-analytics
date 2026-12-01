import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix)

def evaluate_binary_classifier(

    y_true,

    probabilities,

    threshold=0.50

):

    probabilities = np.asarray(
        probabilities
    )

    predictions = (

        probabilities >= threshold

    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        predictions,

        labels=[0, 1]

    ).ravel()

    return {

        "ROC_AUC": roc_auc_score(

            y_true,

            probabilities

        ),

        "Average_Precision":
            average_precision_score(

                y_true,

                probabilities

            ),

        "Accuracy": accuracy_score(

            y_true,

            predictions

        ),

        "Balanced_Accuracy":
            balanced_accuracy_score(

                y_true,

                predictions

            ),

        "Precision": precision_score(

            y_true,

            predictions,

            zero_division=0

        ),

        "Recall": recall_score(

            y_true,

            predictions,

            zero_division=0

        ),

        "F1": f1_score(

            y_true,

            predictions,

            zero_division=0

        ),

        "Brier_Score": brier_score_loss(

            y_true,

            probabilities

        ),

        "Log_Loss": log_loss(

            y_true,

            probabilities,

            labels=[0, 1]

        ),

        "Specificity": (

            tn / (tn + fp)

            if (tn + fp) > 0 else np.nan

        ),

        "True_Negatives": tn,

        "False_Positives": fp,

        "False_Negatives": fn,

        "True_Positives": tp

    }

def probability_logit(probabilities):

    probabilities = np.clip(

        np.asarray(probabilities),

        1e-6,

        1 - 1e-6

    )

    return np.log(

        probabilities /

        (1 - probabilities)

    ).reshape(-1, 1)
