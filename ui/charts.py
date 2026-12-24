from matplotlib.figure import Figure
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def class_balance(y):
    fig = Figure(figsize=(5, 3.5))
    ax = fig.subplots()
    y.value_counts().sort_index().rename({0: "No claim", 1: "Claim"}).plot.bar(ax=ax, rot=0, color=["#4C72B0", "#DD5555"])
    ax.set_title("Class balance")
    ax.set_ylabel("Drivers")
    fig.tight_layout()
    return fig


def feature_chart(df, column, target):
    fig = Figure(figsize=(7, 3.5))
    ax = fig.subplots()
    if df[column].nunique() > 10:
        sns.histplot(data=df, x=column, hue=target, bins=20, stat="density", common_norm=False, element="step", ax=ax)
        ax.set_title(f"{column} by class")
    else:
        df.groupby(column)[target].mean().plot.bar(ax=ax, rot=20, color="#DD5555")
        ax.set_ylabel("Claim rate")
        ax.set_title(f"Claim rate by {column}")
    fig.tight_layout()
    return fig


def correlation(df):
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    return fig


def confusion(matrix, title="Confusion matrix"):
    fig = Figure(figsize=(4, 3.5))
    ax = fig.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=["No claim", "Claim"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def roc(test, name):
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    RocCurveDisplay(fpr=test["fpr"], tpr=test["tpr"], roc_auc=test["auc"], name=name).plot(ax=ax)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("ROC curve")
    fig.tight_layout()
    return fig

