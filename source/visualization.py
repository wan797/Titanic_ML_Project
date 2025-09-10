import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        df = pd.DataFrame({'feature': feature_names, 'importance': importance})
        df = df.sort_values(by='importance', ascending=False).head(top_n)
        plt.figure(figsize=(10,6))
        sns.barplot(x='importance', y='feature', data=df)
        plt.title('Top Feature Importances')
        plt.show()
    else:
        print("Model has no feature_importances_ attribute.")
