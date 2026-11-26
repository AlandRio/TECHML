"""
Tech Acquisition Deal Predictor - desktop app

A GUI on top of test_prediction.py. Pick the CSV files, choose what to predict
(deal size class or deal price), and the app runs every saved model, compares them
with charts and shows the predictions in a searchable table you can export.

Run:  python prediction_app.py
(Run SC_2.py first so the saved_models / saved_preprocessors folders exist.)
"""
import contextlib
import io
import os
import queue
import tempfile
import threading
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.colors
import matplotlib.ticker
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# Work from the project folder so the saved model paths in test_prediction.py resolve
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(APP_DIR)
import test_prediction as tp

# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
FONT = "Segoe UI"
COLORS = {
    "header": "#16213a",
    "header_text": "#ffffff",
    "header_sub": "#a9b4c9",
    "bg": "#f4f6fa",
    "card": "#ffffff",
    "border": "#dde2ea",
    "text": "#191919",
    "text_secondary": "#666666",
    "accent": "#257de0",
    "accent_dark": "#1b64be",
    "accent_light": "#b6d5f8",
    "series_2": "#f47230",
    "grid": "#e6e9ef",
    "good": "#008a17",
    "bad": "#c62828",
    "stripe": "#f7f9fc",
}
# Sequential blue ramp (light -> dark) for the confusion matrix
BLUE_RAMP = ["#f2f7fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

MODEL_NAMES = {
    "best_logistic_regression": "Logistic Regression",
    "best_linear_svm": "Linear SVM",
    "best_poly_svm": "Polynomial SVM",
    "best_knn": "KNN",
    "best_decision_tree": "Decision Tree",
    "best_random_forest_classifier": "Random Forest",
    "stacking_classifier": "Stacking Ensemble",
    "voting_classifier": "Voting Ensemble",
    "best_gradient_boosting": "Gradient Boosting",
    "ordinal_gradient_boosting": "Ordinal Gradient Boosting",
    "linear_regression": "Linear Regression",
    "polynomial_regression": "Polynomial Regression",
    "random_forest_regressor": "Random Forest",
    "xgboost_regressor": "XGBoost",
    "ridge_regression": "Ridge Regression",
    "best_random_forest_regressor": "Random Forest (tuned)",
    "stacking_regressor": "Stacking Ensemble",
}
CLASS_ORDER = ["Small", "Medium", "Large"]

DEFAULT_FILES = {
    "classification": "Acquisitions class.csv",
    "regression": "Acquisitions.csv",
}


def pretty_name(model_name):
    return MODEL_NAMES.get(model_name, model_name.replace("_", " ").title())


def format_money(value):
    if pd.isnull(value):
        return "-"
    if value >= 1e9:
        return "$" + f"{value / 1e9:.2f}".rstrip("0").rstrip(".") + "B"
    if value >= 1e6:
        return f"${value / 1e6:.0f}M"
    return f"${value / 1e3:.0f}K"


# ----------------------------------------------------------------------------
# Running the models (no GUI code here, so it can be tested on its own)
# ----------------------------------------------------------------------------
def run_predictions(mode, acquisitions_file, acquiring_file, acquired_file, founders_file):
    """Run every saved model on the files. Returns a dict with predictions, metrics and the log."""
    is_class = mode == "classification"
    tp.class_flag = is_class
    log = io.StringIO()

    acquisitions = pd.read_csv(acquisitions_file)
    has_labels = ("Deal size class" in acquisitions.columns) if is_class else \
        ("Price" in acquisitions.columns and acquisitions["Price"].notnull().any())

    # test_prediction.py needs a Price column in regression mode, add an empty one if missing
    temp_file = None
    if not is_class and "Price" not in acquisitions.columns:
        acquisitions["Price"] = np.nan
        temp_file = os.path.join(tempfile.gettempdir(), "acquisitions_no_price.csv")
        acquisitions.to_csv(temp_file, index=False)
        acquisitions_file = temp_file

    with warnings.catch_warnings(), contextlib.redirect_stdout(log):
        warnings.simplefilter("ignore")
        class_file = acquisitions_file if (is_class and has_labels) else None
        merged_df = tp.load_and_merge_data(acquisitions_file, acquiring_file, acquired_file, founders_file,
                                           class_file)
        if merged_df is None:
            raise RuntimeError("Could not load the files.\n\n" + log.getvalue())
        names = merged_df[["Acquired Company", "Acquiring Company"]].copy().reset_index(drop=True)

        final_df = tp.preprocess_data(merged_df)
        if final_df is None:
            raise RuntimeError("Could not preprocess the data.\n\n" + log.getvalue())

        predictions_df, metrics_df = tp.run_all_models(final_df)
        if predictions_df is None or predictions_df.empty:
            raise RuntimeError("No model produced predictions.\n\n" + log.getvalue())

    if temp_file is not None and os.path.exists(temp_file):
        os.remove(temp_file)

    # True values (if the file has them)
    if is_class:
        y_true = final_df["deal_size"].reset_index(drop=True) if has_labels else None
    else:
        y_true = final_df["price"].iloc[:, 1].reset_index(drop=True) if has_labels else None

    # Metrics table with readable names, best model first
    score_col = "Accuracy" if is_class else "R²"
    metrics = pd.DataFrame(columns=["model", "name", "score"])
    if has_labels and metrics_df is not None and not metrics_df.empty and score_col in metrics_df.columns:
        metrics = pd.DataFrame({
            "model": metrics_df.index,
            "name": [pretty_name(m) for m in metrics_df.index],
            "score": metrics_df[score_col].astype(float).values,
        })
        if not is_class:
            metrics["mse"] = metrics_df["MSE"].astype(float).values
        metrics = metrics.dropna(subset=["score"]).sort_values("score", ascending=False).reset_index(drop=True)

    suffix = "_Deal_Size" if is_class else "_Price"
    if not metrics.empty:
        best_model = metrics.loc[0, "model"]
    else:
        # No labels to score against: default to the model that did best in cross validation
        preferred = "ordinal_gradient_boosting" if is_class else "best_random_forest_regressor"
        best_model = preferred if preferred + suffix in predictions_df.columns else \
            predictions_df.columns[0].replace(suffix, "")

    return {
        "mode": mode,
        "names": names,
        "predictions": predictions_df.reset_index(drop=True),
        "metrics": metrics,
        "y_true": y_true,
        "best_model": best_model,
        "best_column": best_model + suffix,
        "log": log.getvalue(),
    }


def build_results_table(result):
    """Company names + true value + best model prediction (+ every model's prediction)."""
    names = result["names"]
    preds = result["predictions"]
    best = preds[result["best_column"]]
    table = pd.DataFrame({
        "Acquired company": names["Acquired Company"],
        "Acquirer": names["Acquiring Company"],
    })
    if result["mode"] == "classification":
        if result["y_true"] is not None:
            table["Actual"] = result["y_true"]
        table["Predicted"] = best
        if result["y_true"] is not None:
            table["Correct"] = np.where(table["Actual"] == table["Predicted"], "✓", "✗")
    else:
        if result["y_true"] is not None:
            table["Actual price"] = result["y_true"]
        table["Predicted price"] = best
        if result["y_true"] is not None:
            table["Error %"] = (table["Predicted price"] - table["Actual price"]) / table["Actual price"] * 100
    for col in preds.columns:
        table[pretty_name(col.replace("_Deal_Size", "").replace("_Price", ""))] = preds[col].values
    return table


# ----------------------------------------------------------------------------
# Charts (each one draws on a matplotlib Figure)
# ----------------------------------------------------------------------------
def style_axes(ax):
    ax.set_facecolor(COLORS["card"])
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["border"])
    ax.tick_params(colors=COLORS["text_secondary"], labelsize=9, length=0)
    ax.title.set_color(COLORS["text"])


def chart_message(fig, message):
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color=COLORS["text_secondary"],
            wrap=True)


def chart_model_comparison(fig, result):
    """Horizontal bars, one per model, best model highlighted."""
    metrics = result["metrics"]
    if metrics.empty:
        chart_message(fig, "This file has no true values, so models can't be scored.\n"
                           "See the Predictions tab for the predicted values.")
        return
    is_class = result["mode"] == "classification"
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    style_axes(ax)

    data = metrics.iloc[::-1]  # best on top
    scores = data["score"].clip(lower=-1).values  # very negative R² would squash the chart
    colors = [COLORS["accent"] if m == result["best_model"] else COLORS["accent_light"] for m in data["model"]]
    bars = ax.barh(data["name"], scores, color=colors, height=0.62, edgecolor=COLORS["card"], linewidth=2)

    for bar, value, raw in zip(bars, scores, data["score"].values):
        label = f"{raw * 100:.1f}%" if is_class else f"{raw:.2f}"
        x = max(value, 0)
        ax.text(x + 0.01, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=9,
                color=COLORS["text"])

    if is_class:
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title("Accuracy by model", loc="left", fontsize=12, fontweight="bold", pad=12)
    else:
        ax.set_xlim(min(0, scores.min() - 0.05), 1.08)
        ax.axvline(0, color=COLORS["border"], linewidth=1)
        ax.set_title("R² by model (1.0 = perfect)", loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()


def chart_confusion_matrix(fig, result):
    """Rows = actual class, columns = predicted class, for the best model."""
    if result["y_true"] is None:
        chart_message(fig, "This file has no true deal sizes, so there is no confusion matrix.")
        return
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    y_true = result["y_true"].values
    y_pred = result["predictions"][result["best_column"]].values
    labels = [c for c in CLASS_ORDER if c in set(y_true) | set(y_pred)]
    matrix = np.array([[np.sum((y_true == a) & (y_pred == p)) for p in labels] for a in labels])

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(matrix.max(), 1))
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i, j]
            dark_cell = value > matrix.max() * 0.55
            ax.text(j, i, str(value), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="#ffffff" if dark_cell else COLORS["text"])
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted", color=COLORS["text_secondary"])
    ax.set_ylabel("Actual", color=COLORS["text_secondary"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=COLORS["text"], labelsize=10)
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color=COLORS["card"], linewidth=3)
    ax.tick_params(which="minor", length=0)
    accuracy = np.trace(matrix) / matrix.sum()
    ax.set_title(f"Confusion matrix - {pretty_name(result['best_model'])} ({accuracy * 100:.1f}% correct)",
                 loc="left", fontsize=12, fontweight="bold", pad=12, color=COLORS["text"])
    fig.tight_layout()


def chart_class_distribution(fig, result):
    """How many deals of each size: actual vs predicted (grouped bars)."""
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    style_axes(ax)
    y_pred = result["predictions"][result["best_column"]]
    x = np.arange(len(CLASS_ORDER))
    pred_counts = [int((y_pred == c).sum()) for c in CLASS_ORDER]

    if result["y_true"] is not None:
        true_counts = [int((result["y_true"] == c).sum()) for c in CLASS_ORDER]
        width = 0.36
        b1 = ax.bar(x - width / 2 - 0.01, true_counts, width, label="Actual", color=COLORS["accent"])
        b2 = ax.bar(x + width / 2 + 0.01, pred_counts, width, label="Predicted", color=COLORS["series_2"])
        groups = [b1, b2]
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=9,
                  labelcolor=COLORS["text"])
    else:
        groups = [ax.bar(x, pred_counts, 0.5, label="Predicted", color=COLORS["accent"])]
    for group in groups:
        for bar in group:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(int(bar.get_height())),
                    ha="center", va="bottom", fontsize=9, color=COLORS["text"])
    ax.set_xticks(x, CLASS_ORDER)
    ax.set_ylabel("Number of deals", color=COLORS["text_secondary"])
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Deal sizes - {pretty_name(result['best_model'])}", loc="left", fontsize=12,
                 fontweight="bold", pad=22)
    ax.set_ylim(0, max(pred_counts + ([max(true_counts)] if result["y_true"] is not None else [])) * 1.18)
    fig.tight_layout()


def chart_predicted_vs_actual(fig, result):
    """Scatter of predicted vs actual price on log axes. Returns the scatter so hover can use it."""
    if result["y_true"] is None:
        chart_message(fig, "This file has no actual prices, so there is nothing to compare against.")
        return None
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    style_axes(ax)
    actual = result["y_true"].values.astype(float)
    predicted = result["predictions"][result["best_column"]].values.astype(float)
    ok = (actual > 0) & (predicted > 0)
    low = min(actual[ok].min(), predicted[ok].min()) * 0.7
    high = max(actual[ok].max(), predicted[ok].max()) * 1.4
    ax.plot([low, high], [low, high], color=COLORS["text_secondary"], linewidth=1, linestyle="--",
            label="Perfect prediction")
    scatter = ax.scatter(actual[ok], predicted[ok], s=40, color=COLORS["accent"], alpha=0.75,
                         edgecolors=COLORS["card"], linewidths=1.5, label="Deal")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    money = matplotlib.ticker.FuncFormatter(lambda v, _: format_money(v))
    ax.xaxis.set_major_formatter(money)
    ax.yaxis.set_major_formatter(money)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(COLORS["border"])
    ax.set_xlabel("Actual price", color=COLORS["text_secondary"])
    ax.set_ylabel("Predicted price", color=COLORS["text_secondary"])
    ax.grid(color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=COLORS["text"])
    ax.set_title(f"Predicted vs actual price - {pretty_name(result['best_model'])}  (hover a dot for the deal)",
                 loc="left", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return scatter, np.where(ok)[0]


def chart_error_distribution(fig, result):
    """Histogram of how far off the price predictions are (x times too high / too low)."""
    if result["y_true"] is None:
        chart_message(fig, "This file has no actual prices, so errors can't be measured.")
        return
    fig.clear()
    fig.patch.set_facecolor(COLORS["card"])
    ax = fig.add_subplot(111)
    style_axes(ax)
    actual = result["y_true"].values.astype(float)
    predicted = result["predictions"][result["best_column"]].values.astype(float)
    ok = (actual > 0) & (predicted > 0)
    ratio = np.clip(np.log10(predicted[ok] / actual[ok]), -1.99, 1.99)  # extremes go in the end bins
    ax.hist(ratio, bins=np.arange(-2, 2.01, 0.2), color=COLORS["accent"], edgecolor=COLORS["card"], linewidth=2)
    ax.axvline(0, color=COLORS["text_secondary"], linewidth=1, linestyle="--")
    ticks = [-2, -1, 0, 1, 2]
    ax.set_xticks(ticks, ["100x too low", "10x too low", "exact", "10x too high", "100x too high"])
    within_2x = np.mean(np.abs(ratio) <= np.log10(2)) * 100
    ax.set_ylabel("Number of deals", color=COLORS["text_secondary"])
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"How far off the predictions are - {within_2x:.0f}% are within 2x of the real price",
                 loc="left", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()


# ----------------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------------
class PredictionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tech Acquisition Deal Predictor")
        self.geometry("1280x800")
        self.minsize(1080, 680)
        self.configure(bg=COLORS["bg"])
        self.result = None
        self.table = None
        self.jobs = queue.Queue()
        self.hover = None

        self.setup_styles()
        self.build_header()
        body = tk.Frame(self, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.build_sidebar(body)
        self.build_main(body)
        self.set_default_files()

    # ---------- styling ----------
    def setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=COLORS["bg"], foreground=COLORS["text"])
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure("Card.TLabel", background=COLORS["card"], foreground=COLORS["text"])
        style.configure("Muted.TLabel", background=COLORS["card"], foreground=COLORS["text_secondary"],
                        font=(FONT, 9))
        style.configure("Section.TLabel", background=COLORS["card"], foreground=COLORS["text"],
                        font=(FONT, 11, "bold"))
        style.configure("Card.TRadiobutton", background=COLORS["card"], font=(FONT, 10))
        style.map("Card.TRadiobutton", background=[("active", COLORS["card"])])
        style.configure("Accent.TButton", font=(FONT, 11, "bold"), foreground="#ffffff",
                        background=COLORS["accent"], borderwidth=0, padding=(12, 10))
        style.map("Accent.TButton", background=[("disabled", COLORS["accent_light"]),
                                                ("active", COLORS["accent_dark"])])
        style.configure("TButton", padding=(8, 4), background="#eef1f6", borderwidth=1,
                        bordercolor=COLORS["border"])
        style.configure("TNotebook", background=COLORS["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", font=(FONT, 10), padding=(16, 8), background="#e8ecf2",
                        borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", COLORS["card"])],
                  foreground=[("selected", COLORS["accent_dark"])])
        style.configure("Treeview", font=(FONT, 9), rowheight=26, background=COLORS["card"],
                        fieldbackground=COLORS["card"], borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"), background="#eef1f6",
                        foreground=COLORS["text"], borderwidth=0, padding=(6, 6))
        style.map("Treeview", background=[("selected", COLORS["accent_light"])],
                  foreground=[("selected", COLORS["text"])])
        style.configure("Horizontal.TProgressbar", background=COLORS["accent"], troughcolor="#e8ecf2",
                        borderwidth=0)

    def card(self, parent, **pack):
        frame = tk.Frame(parent, bg=COLORS["card"], highlightbackground=COLORS["border"], highlightthickness=1)
        frame.pack(**pack)
        return frame

    # ---------- header ----------
    def build_header(self):
        header = tk.Frame(self, bg=COLORS["header"], height=74)
        header.pack(fill="x", pady=(0, 16))
        header.pack_propagate(False)
        tk.Label(header, text="Tech Acquisition Deal Predictor", bg=COLORS["header"], fg=COLORS["header_text"],
                 font=(FONT, 17, "bold")).pack(anchor="w", padx=22, pady=(12, 0))
        tk.Label(header, text="Predict the size and price of tech acquisitions with 10 machine learning models",
                 bg=COLORS["header"], fg=COLORS["header_sub"], font=(FONT, 10)).pack(anchor="w", padx=22)

    # ---------- left panel ----------
    def build_sidebar(self, parent):
        side = self.card(parent, side="left", fill="y", padx=(0, 16))
        side.configure(width=330)
        side.pack_propagate(False)
        inner = ttk.Frame(side, style="Card.TFrame")
        inner.pack(fill="both", expand=True, padx=18, pady=16)

        ttk.Label(inner, text="1. What to predict", style="Section.TLabel").pack(anchor="w")
        self.mode = tk.StringVar(value="classification")
        ttk.Radiobutton(inner, text="Deal size  (Small / Medium / Large)", value="classification",
                        variable=self.mode, style="Card.TRadiobutton",
                        command=self.set_default_files).pack(anchor="w", pady=(8, 2))
        ttk.Radiobutton(inner, text="Deal price  (in dollars)", value="regression", variable=self.mode,
                        style="Card.TRadiobutton", command=self.set_default_files).pack(anchor="w", pady=2)

        ttk.Label(inner, text="2. Data files", style="Section.TLabel").pack(anchor="w", pady=(20, 4))
        self.files = {}
        for key, label in [("acquisitions", "Acquisitions"), ("acquiring", "Acquiring companies"),
                           ("acquired", "Acquired companies"), ("founders", "Founders & board members")]:
            self.files[key] = tk.StringVar()
            ttk.Label(inner, text=label, style="Muted.TLabel").pack(anchor="w", pady=(8, 1))
            row = ttk.Frame(inner, style="Card.TFrame")
            row.pack(fill="x")
            entry = ttk.Entry(row, textvariable=self.files[key], font=(FONT, 9))
            entry.pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse", width=8,
                       command=lambda k=key: self.browse(k)).pack(side="left", padx=(6, 0))

        ttk.Label(inner, text="3. Run", style="Section.TLabel").pack(anchor="w", pady=(22, 8))
        self.run_button = ttk.Button(inner, text="▶  Run predictions", style="Accent.TButton",
                                     command=self.start_run)
        self.run_button.pack(fill="x")
        self.progress = ttk.Progressbar(inner, mode="indeterminate", style="Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=(10, 4))
        self.status = ttk.Label(inner, text="Ready. Pick the files and press Run.", style="Muted.TLabel",
                                wraplength=290, justify="left")
        self.status.pack(anchor="w")

        ttk.Label(inner, text="Scores are measured on the selected file. If that file was also used for "
                              "training, they will be higher than on brand-new deals.",
                  style="Muted.TLabel", wraplength=290, justify="left").pack(side="bottom", anchor="w")

    # ---------- right side ----------
    def build_main(self, parent):
        main = tk.Frame(parent, bg=COLORS["bg"])
        main.pack(side="left", fill="both", expand=True)

        cards = tk.Frame(main, bg=COLORS["bg"])
        cards.pack(fill="x", pady=(0, 12))
        self.stat_values = {}
        for i, (key, title) in enumerate([("rows", "Deals predicted"), ("best", "Best model"),
                                          ("score", "Best score")]):
            box = tk.Frame(cards, bg=COLORS["card"], highlightbackground=COLORS["border"], highlightthickness=1)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 12, 0))
            cards.columnconfigure(i, weight=1)
            tk.Label(box, text=title, bg=COLORS["card"], fg=COLORS["text_secondary"],
                     font=(FONT, 9)).pack(anchor="w", padx=16, pady=(12, 0))
            value = tk.Label(box, text="-", bg=COLORS["card"], fg=COLORS["text"], font=(FONT, 18, "bold"))
            value.pack(anchor="w", padx=16, pady=(0, 12))
            self.stat_values[key] = value

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True)
        self.chart_tabs = []
        for _ in range(3):
            frame = tk.Frame(self.tabs, bg=COLORS["card"])
            fig = Figure(figsize=(8, 5), dpi=100)
            fig.patch.set_facecolor(COLORS["card"])
            canvas = FigureCanvasTkAgg(fig, master=frame)
            toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side="bottom", fill="x")
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
            chart_message(fig, "Run the predictions to see this chart.")
            self.chart_tabs.append((frame, fig, canvas))
            self.tabs.add(frame, text="Chart")
        self.build_table_tab()
        self.build_log_tab()
        self.name_chart_tabs()

    def build_table_tab(self):
        frame = tk.Frame(self.tabs, bg=COLORS["card"])
        top = tk.Frame(frame, bg=COLORS["card"])
        top.pack(fill="x", padx=12, pady=10)
        tk.Label(top, text="Search", bg=COLORS["card"], fg=COLORS["text_secondary"], font=(FONT, 9)).pack(side="left")
        self.search = tk.StringVar()
        self.search.trace_add("write", lambda *_: self.fill_table())
        ttk.Entry(top, textvariable=self.search, width=30).pack(side="left", padx=8)
        ttk.Button(top, text="Export to CSV", command=self.export_csv).pack(side="right")
        self.table_count = tk.Label(top, text="", bg=COLORS["card"], fg=COLORS["text_secondary"], font=(FONT, 9))
        self.table_count.pack(side="right", padx=12)

        holder = tk.Frame(frame, bg=COLORS["card"])
        holder.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.tree = ttk.Treeview(holder, show="headings")
        ys = ttk.Scrollbar(holder, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(holder, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        self.tree.tag_configure("stripe", background=COLORS["stripe"])
        self.tree.tag_configure("wrong", foreground=COLORS["bad"])
        self.tabs.add(frame, text="Predictions")

    def build_log_tab(self):
        frame = tk.Frame(self.tabs, bg=COLORS["card"])
        self.log_text = tk.Text(frame, font=("Consolas", 9), bg=COLORS["card"], fg=COLORS["text"],
                                relief="flat", padx=12, pady=10)
        self.log_text.pack(fill="both", expand=True)
        self.tabs.add(frame, text="Log")

    def name_chart_tabs(self):
        if self.mode.get() == "classification":
            names = ["Model comparison", "Confusion matrix", "Deal sizes"]
        else:
            names = ["Model comparison", "Predicted vs actual", "Error distribution"]
        for (frame, _, _), name in zip(self.chart_tabs, names):
            self.tabs.tab(frame, text=name)

    # ---------- actions ----------
    def set_default_files(self):
        defaults = {
            "acquisitions": DEFAULT_FILES[self.mode.get()],
            "acquiring": "Acquiring Tech Companies.csv",
            "acquired": "Acquired Tech Companies.csv",
            "founders": "Founders and Board Members.csv",
        }
        for key, name in defaults.items():
            path = os.path.join(APP_DIR, name)
            if key == "acquisitions" or not self.files[key].get():
                self.files[key].set(path if os.path.exists(path) else "")

    def browse(self, key):
        path = filedialog.askopenfilename(title="Choose a CSV file", initialdir=APP_DIR,
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.files[key].set(path)

    def start_run(self):
        paths = {k: v.get() for k, v in self.files.items()}
        missing = [k for k, p in paths.items() if not p or not os.path.exists(p)]
        if missing:
            messagebox.showwarning("Missing files", "Please choose these files first:\n- " + "\n- ".join(missing))
            return
        if not os.path.isdir(os.path.join(APP_DIR, "saved_models")):
            messagebox.showerror("No saved models", "The saved_models folder was not found.\nRun SC_2.py first.")
            return
        self.run_button.state(["disabled"])
        self.progress.start(12)
        self.status.configure(text="Running all models... this can take a few seconds.")
        mode = self.mode.get()

        def work():
            try:
                result = run_predictions(mode, paths["acquisitions"], paths["acquiring"], paths["acquired"],
                                         paths["founders"])
                self.jobs.put(("ok", result))
            except Exception as error:
                self.jobs.put(("error", str(error)))

        threading.Thread(target=work, daemon=True).start()
        self.after(100, self.check_job)

    def check_job(self):
        try:
            kind, payload = self.jobs.get_nowait()
        except queue.Empty:
            self.after(100, self.check_job)
            return
        self.progress.stop()
        self.run_button.state(["!disabled"])
        if kind == "error":
            self.status.configure(text="Something went wrong. See the Log tab.")
            self.log_text.delete("1.0", "end")
            self.log_text.insert("end", payload)
            messagebox.showerror("Error", payload[:800])
            return
        self.show_result(payload)

    def show_result(self, result):
        self.result = result
        is_class = result["mode"] == "classification"
        rows = len(result["predictions"])
        self.stat_values["rows"].configure(text=f"{rows}")
        self.stat_values["best"].configure(text=pretty_name(result["best_model"]))
        if result["metrics"].empty:
            self.stat_values["score"].configure(text="no labels")
        else:
            score = result["metrics"].loc[0, "score"]
            self.stat_values["score"].configure(text=f"{score * 100:.1f}% accuracy" if is_class
                                                else f"R² {score:.2f}")
        self.status.configure(text=f"Done - {rows} deals predicted by {result['predictions'].shape[1]} models.")

        self.name_chart_tabs()
        (_, f1, c1), (_, f2, c2), (_, f3, c3) = self.chart_tabs
        chart_model_comparison(f1, result)
        self.disconnect_hover()
        if is_class:
            chart_confusion_matrix(f2, result)
            chart_class_distribution(f3, result)
        else:
            scatter = chart_predicted_vs_actual(f2, result)
            if scatter is not None:
                self.connect_hover(f2, c2, *scatter)
            chart_error_distribution(f3, result)
        for canvas in (c1, c2, c3):
            canvas.draw_idle()

        self.table = build_results_table(result)
        self.fill_table()
        self.log_text.delete("1.0", "end")
        self.log_text.insert("end", result["log"])
        self.tabs.select(0)

    # ---------- hover on the price scatter ----------
    def connect_hover(self, fig, canvas, scatter, row_index):
        ax = scatter.axes
        note = ax.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points", fontsize=9,
                           bbox=dict(boxstyle="round,pad=0.5", fc=COLORS["card"], ec=COLORS["border"]),
                           color=COLORS["text"])
        note.set_visible(False)
        names = self.result["names"]
        actual = self.result["y_true"].values
        predicted = self.result["predictions"][self.result["best_column"]].values

        def on_move(event):
            if event.inaxes != ax:
                if note.get_visible():
                    note.set_visible(False)
                    canvas.draw_idle()
                return
            hit, info = scatter.contains(event)
            if hit:
                i = row_index[info["ind"][0]]
                note.xy = scatter.get_offsets()[info["ind"][0]]
                note.set_text(f"{names.loc[i, 'Acquiring Company']} → {names.loc[i, 'Acquired Company']}\n"
                              f"Actual: {format_money(actual[i])}   Predicted: {format_money(predicted[i])}")
                note.set_visible(True)
                canvas.draw_idle()
            elif note.get_visible():
                note.set_visible(False)
                canvas.draw_idle()

        self.hover = (canvas, canvas.mpl_connect("motion_notify_event", on_move))

    def disconnect_hover(self):
        if self.hover is not None:
            canvas, cid = self.hover
            canvas.mpl_disconnect(cid)
            self.hover = None

    # ---------- table ----------
    def fill_table(self):
        if self.table is None:
            return
        table = self.table
        text = self.search.get().strip().lower()
        if text:
            mask = table["Acquired company"].astype(str).str.lower().str.contains(text, regex=False) | \
                   table["Acquirer"].astype(str).str.lower().str.contains(text, regex=False)
            table = table[mask]
        columns = list(table.columns)
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = columns
        for col in columns:
            wide = col in ("Acquired company", "Acquirer")
            self.tree.heading(col, text=col, command=lambda c=col: self.sort_table(c))
            self.tree.column(col, width=170 if wide else 120, minwidth=70, anchor="w" if wide else "center",
                             stretch=wide)
        for n, (_, row) in enumerate(table.iterrows()):
            values = [self.format_cell(col, row[col]) for col in columns]
            tags = ["stripe"] if n % 2 else []
            if row.get("Correct") == "✗":
                tags.append("wrong")
            self.tree.insert("", "end", values=values, tags=tags)
        self.table_count.configure(text=f"{len(table)} of {len(self.table)} deals")

    def format_cell(self, col, value):
        if isinstance(value, (float, np.floating)):
            if pd.isnull(value):
                return "-"
            if col == "Error %":
                return f"{value:+.0f}%"
            return format_money(value)
        return value

    def sort_table(self, col):
        if self.table is None:
            return
        ascending = getattr(self, "_sort", (None, False)) != (col, True)
        self.table = self.table.sort_values(col, ascending=ascending)
        self._sort = (col, ascending)
        self.fill_table()

    def export_csv(self):
        if self.table is None:
            messagebox.showinfo("Nothing to export", "Run the predictions first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="predictions.csv",
                                            filetypes=[("CSV files", "*.csv")])
        if path:
            self.table.to_csv(path, index=False)
            self.status.configure(text=f"Saved {os.path.basename(path)}")


if __name__ == "__main__":
    app = PredictionApp()
    app.mainloop()
