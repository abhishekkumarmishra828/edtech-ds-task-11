from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "wine.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
TRANSFORMED_PATH = OUTPUT_DIR / "transformed_wine_pca.csv"
VARIANCE_PATH = OUTPUT_DIR / "explained_variance.csv"
COMPONENTS_PATH = OUTPUT_DIR / "pca_components.csv"
MODEL_SUMMARY_PATH = OUTPUT_DIR / "pca_model_summary.json"
VARIANCE_PLOT_PATH = OUTPUT_DIR / "variance_plot.svg"
PCA_2D_PLOT_PATH = OUTPUT_DIR / "pca_2d_visualization.svg"
REPORT_PATH = OUTPUT_DIR / "task11_pca_report.txt"

FEATURE_COLUMNS = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315",
    "proline",
]
COLORS = {"class_1": "#1c7ed6", "class_2": "#2f9e44", "class_3": "#e67700"}


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1
    return (values - mean) / std, mean, std


def run_pca(x_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    covariance = np.cov(x_scaled, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    explained_ratio = eigenvalues / eigenvalues.sum()
    transformed = x_scaled @ eigenvectors
    return transformed, eigenvalues, eigenvectors, explained_ratio


def scale(value: float, src_min: float, src_max: float, dst_min: float, dst_max: float) -> float:
    if src_max == src_min:
        return (dst_min + dst_max) / 2
    return dst_min + ((value - src_min) / (src_max - src_min)) * (dst_max - dst_min)


def create_variance_svg(variance_df: pd.DataFrame) -> None:
    width, height = 920, 560
    left, top = 80, 60
    plot_w, plot_h = 740, 380
    max_ratio = variance_df["explained_variance_ratio"].max()
    bar_gap = 8
    bar_w = (plot_w - (len(variance_df) - 1) * bar_gap) / len(variance_df)

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="460" y="34" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">PCA Explained Variance</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]

    cumulative_points = []
    for i, row in enumerate(variance_df.itertuples(index=False)):
        x = left + i * (bar_w + bar_gap)
        h = scale(row.explained_variance_ratio, 0, max_ratio, 0, plot_h)
        y = top + plot_h - h
        elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#74c0fc"/>')
        elements.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="Arial" font-size="10">{int(row.component)}</text>')
        cy = scale(row.cumulative_variance_ratio, 0, 1, top + plot_h, top)
        cx = x + bar_w / 2
        cumulative_points.append((cx, cy, row.cumulative_variance_ratio))

    for (x1, y1, _), (x2, y2, _) in zip(cumulative_points[:-1], cumulative_points[1:]):
        elements.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#e03131" stroke-width="3"/>')
    for x, y, ratio in cumulative_points:
        elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#e03131"/>')

    elements.append('<text x="460" y="535" text-anchor="middle" font-family="Arial" font-size="14">Principal components</text>')
    elements.append('<text x="25" y="250" transform="rotate(-90 25,250)" text-anchor="middle" font-family="Arial" font-size="14">Explained variance ratio</text>')
    elements.append('<text x="760" y="82" font-family="Arial" font-size="13" fill="#e03131">red line = cumulative variance</text>')
    elements.append("</svg>")
    VARIANCE_PLOT_PATH.write_text("\n".join(elements), encoding="utf-8")


def create_pca_2d_svg(transformed_df: pd.DataFrame) -> None:
    width, height = 900, 620
    left, top = 90, 60
    plot_w, plot_h = 680, 440
    x_min, x_max = transformed_df["PC1"].min(), transformed_df["PC1"].max()
    y_min, y_max = transformed_df["PC2"].min(), transformed_df["PC2"].max()

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="450" y="34" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">Wine Dataset PCA 2D Visualization</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8f9fa" stroke="#333"/>',
    ]

    for row in transformed_df.itertuples(index=False):
        x = scale(row.PC1, x_min, x_max, left + 16, left + plot_w - 16)
        y = scale(row.PC2, y_min, y_max, top + plot_h - 16, top + 16)
        color = COLORS[row.wine_class]
        elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" opacity="0.80"/>')

    legend_x = 790
    for i, (label, color) in enumerate(COLORS.items()):
        y = 90 + i * 26
        elements.append(f'<circle cx="{legend_x}" cy="{y}" r="6" fill="{color}"/>')
        elements.append(f'<text x="{legend_x + 14}" y="{y + 5}" font-family="Arial" font-size="13">{label}</text>')

    elements.append('<text x="430" y="555" text-anchor="middle" font-family="Arial" font-size="14">PC1</text>')
    elements.append('<text x="28" y="285" transform="rotate(-90 28,285)" text-anchor="middle" font-family="Arial" font-size="14">PC2</text>')
    elements.append("</svg>")
    PCA_2D_PLOT_PATH.write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)

    missing_values = df.isnull().sum()
    class_counts = df["wine_class"].value_counts().sort_index()
    x_raw = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_scaled, mean, std = standardize(x_raw)
    transformed, eigenvalues, eigenvectors, explained_ratio = run_pca(x_scaled)
    cumulative_ratio = np.cumsum(explained_ratio)

    transformed_df = pd.DataFrame(
        {
            "sample_id": df["sample_id"],
            "wine_class": df["wine_class"],
            "PC1": transformed[:, 0],
            "PC2": transformed[:, 1],
            "PC3": transformed[:, 2],
        }
    )
    transformed_df.to_csv(TRANSFORMED_PATH, index=False)

    variance_df = pd.DataFrame(
        {
            "component": np.arange(1, len(explained_ratio) + 1),
            "eigenvalue": eigenvalues,
            "explained_variance_ratio": explained_ratio,
            "cumulative_variance_ratio": cumulative_ratio,
        }
    )
    variance_df.to_csv(VARIANCE_PATH, index=False)

    components_df = pd.DataFrame(
        eigenvectors[:, :3],
        index=FEATURE_COLUMNS,
        columns=["PC1_loading", "PC2_loading", "PC3_loading"],
    )
    components_df.to_csv(COMPONENTS_PATH)

    create_variance_svg(variance_df)
    create_pca_2d_svg(transformed_df)

    components_for_90 = int(np.argmax(cumulative_ratio >= 0.90) + 1)
    summary = {
        "algorithm": "Manual PCA using covariance eigen decomposition",
        "dataset": "Wine",
        "features": FEATURE_COLUMNS,
        "rows": int(df.shape[0]),
        "original_feature_count": len(FEATURE_COLUMNS),
        "components_for_90_percent_variance": components_for_90,
        "pc1_variance_ratio": float(explained_ratio[0]),
        "pc2_variance_ratio": float(explained_ratio[1]),
        "pc1_pc2_cumulative_variance": float(cumulative_ratio[1]),
        "scaler": {
            "mean": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, mean)},
            "std": {feature: float(value) for feature, value in zip(FEATURE_COLUMNS, std)},
        },
        "explained_variance": variance_df.to_dict(orient="records"),
    }
    MODEL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    top_pc1_features = components_df["PC1_loading"].abs().sort_values(ascending=False).head(5)
    top_pc2_features = components_df["PC2_loading"].abs().sort_values(ascending=False).head(5)

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 11")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Principal Component Analysis (PCA) using Wine Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Original feature columns: {len(FEATURE_COLUMNS)}")
    lines.append("")
    lines.append("2. Missing Values")
    lines.append(missing_values.to_string())
    lines.append("")
    lines.append("3. Class Distribution")
    lines.append(class_counts.to_string())
    lines.append("")
    lines.append("4. Explained Variance")
    lines.append(variance_df.head(8).to_string(index=False))
    lines.append(f"PC1 variance ratio: {explained_ratio[0]:.4f}")
    lines.append(f"PC2 variance ratio: {explained_ratio[1]:.4f}")
    lines.append(f"PC1 + PC2 cumulative variance: {cumulative_ratio[1]:.4f}")
    lines.append(f"Components needed for 90% variance: {components_for_90}")
    lines.append("")
    lines.append("5. Top Absolute Feature Loadings")
    lines.append("PC1:")
    lines.append(top_pc1_features.to_string())
    lines.append("PC2:")
    lines.append(top_pc2_features.to_string())
    lines.append("")
    lines.append("6. Interpretation")
    lines.append("- PCA reduced 13 original wine features into principal components.")
    lines.append("- PC1 captures the largest variance direction in the standardized data.")
    lines.append("- PC1 and PC2 together provide a compact 2D view of class separation.")
    lines.append("- Explained variance ratio shows how much information each component preserves.")
    lines.append("")
    lines.append("7. Output Files")
    lines.append("outputs/transformed_wine_pca.csv")
    lines.append("outputs/explained_variance.csv")
    lines.append("outputs/pca_components.csv")
    lines.append("outputs/variance_plot.svg")
    lines.append("outputs/pca_2d_visualization.svg")
    lines.append("outputs/pca_model_summary.json")
    lines.append("outputs/task11_pca_report.txt")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("")
    print(f"Transformed dataset saved to: {TRANSFORMED_PATH}")
    print(f"Variance plot saved to: {VARIANCE_PLOT_PATH}")
    print(f"2D PCA plot saved to: {PCA_2D_PLOT_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
