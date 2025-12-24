from sklearn.metrics import accuracy_score, roc_auc_score

# Example
y_true = [0,1,1,0,1]
y_pred = [0.1,0.8,0.7,0.2,0.9]

print("Accuracy:", accuracy_score(y_true, [p>0.5 for p in y_pred]))
print("AUC:", roc_auc_score(y_true, y_pred))
