import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.metrics import ndcg_score

# ----------------------------
# 1. Ground truth & predictions
# ----------------------------
y_true = [1, 0, 1, 1, 0]
y_pred = [1, 0, 1, 0, 0]

# ----------------------------
# 2. Binary Metrics
# ----------------------------
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\n=== BINARY METRICS ===")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# ----------------------------
# 3. Confusion Matrix
# ----------------------------
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\n=== CONFUSION MATRIX VALUES ===")
print(f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")

# ----------------------------
# 4. Confusion Matrix Diagram
# ----------------------------
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()

labels = ["Negative", "Positive"]
plt.xticks([0, 1], labels)
plt.yticks([0, 1], labels)

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()

# ----------------------------
# 5. Evaluation Metrics Bar Chart
# ----------------------------
metric_names = ["Precision", "Recall", "F1-score"]
metric_values = [precision, recall, f1]

plt.figure()
plt.bar(metric_names, metric_values)
plt.ylim(0, 1)
plt.title("Classification Evaluation Metrics")
plt.ylabel("Score")

for i, value in enumerate(metric_values):
    plt.text(i, value + 0.02, f"{value:.2f}", ha="center")

plt.tight_layout()
plt.show()

# ----------------------------
# 6. nDCG Example
# ----------------------------
true_relevance = np.asarray([[3, 2, 0, 1, 0]])
model_scores = np.asarray([[0.92, 0.80, 0.35, 0.52, 0.10]])

print("\n=== RANKING METRICS ===")
print("nDCG:", ndcg_score(true_relevance, model_scores))

# ----------------------------
# 7. MAP Calculation
# ----------------------------
def average_precision(relevances):
    score = 0.0
    hits = 0.0
    for i, rel in enumerate(relevances):
        if rel == 1:
            hits += 1
            score += hits / (i + 1)
    return score / max(1, sum(relevances))

def mean_average_precision(list_of_relevances):
    return np.mean([average_precision(rel) for rel in list_of_relevances])

relevance_lists = [
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 0]
]

print("MAP:", mean_average_precision(relevance_lists))

# ----------------------------
# 8. MRR Calculation
# ----------------------------
def mean_reciprocal_rank(ranks):
    return np.mean([1 / (rank + 1) for rank in ranks])

ranks = [0, 2, 1, 4]
print("MRR:", mean_reciprocal_rank(ranks))
