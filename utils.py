import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, title: str, outpath: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=120)
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=[0,1], yticklabels=[0,1],
           ylabel='True label', xlabel='Predicted label',
           title=title)
    # Show numbers
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_decision_boundary_2d(model, X, y, title: str, outpath: str, scaler=None):
    'Plot a 2D decision boundary for Age vs EstimatedSalary.'
    import numpy as np
    import matplotlib.pyplot as plt

    x_min, x_max = X[:, 0].min() - 5, X[:, 0].max() + 5
    y_min, y_max = X[:, 1].min() - 1000, X[:, 1].max() + 1000
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Scale if needed (for models trained on scaled features)
    Z_input = grid.copy()
    if scaler is not None:
        Z_input = scaler.transform(Z_input)

    # Some models expose decision_function, others have predict_proba
    if hasattr(model, "decision_function"):
        Z_scores = model.decision_function(Z_input)
        if Z_scores.ndim > 1:
            Z = np.argmax(Z_scores, axis=1)
        else:
            Z = (Z_scores >= 0).astype(int)
    elif hasattr(model, "predict_proba"):
        Z = (model.predict_proba(Z_input)[:, 1] >= 0.5).astype(int)
    else:
        Z = model.predict(Z_input)

    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120)
    ax.contourf(xx, yy, Z, alpha=0.2)
    # scatter raw X,y for interpretability
    ax.scatter(X[y==0, 0], X[y==0, 1], s=12, label="No Purchase")
    ax.scatter(X[y==1, 0], X[y==1, 1], s=12, label="Purchased")
    ax.set_xlabel("Age")
    ax.set_ylabel("EstimatedSalary")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)