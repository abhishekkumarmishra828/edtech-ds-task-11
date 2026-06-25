# Edutech Solution Data Science Internship - Task 11

## Task

Task 11 ka topic hai **Principal Component Analysis (PCA)**. PDF ke according Wine Dataset par ye steps complete karne the:

- Dimensionality reduction apply karna
- Transformed dataset generate karna
- Explained variance ratio analyze karna
- Data ko 2D mein visualize karna
- Variance plot banana

## Dataset

Dataset file:

```text
data/wine.csv
```

Dataset mein wine samples aur 13 numerical chemical features hain.

Target/reference column:

```text
wine_class
```

PCA unsupervised technique hai, isliye `wine_class` PCA fit karne mein use nahi hota. Iska use sirf 2D visualization mein color/group reference ke liye kiya gaya.

## Files

```text
README.md
pca_wine.py
requirements.txt
data/wine.csv
outputs/transformed_wine_pca.csv
outputs/explained_variance.csv
outputs/pca_components.csv
outputs/variance_plot.svg
outputs/pca_2d_visualization.svg
outputs/pca_model_summary.json
outputs/task11_pca_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/wine.csv")
```

### 2. Selected Numerical Features

13 wine chemistry features were selected for PCA:

```text
alcohol
malic_acid
ash
alcalinity_of_ash
magnesium
total_phenols
flavanoids
nonflavanoid_phenols
proanthocyanins
color_intensity
hue
od280_od315
proline
```

### 3. Checked Missing Values

```python
df.isnull().sum()
```

The dataset has no missing values.

### 4. Standardized Features

PCA is affected by feature scale, so all features were standardized:

```text
scaled_value = (value - mean) / standard_deviation
```

This ensures large-scale features like `proline` do not dominate smaller-scale features.

### 5. Applied PCA

PCA was implemented using covariance matrix eigen decomposition.

Steps:

1. Standardize features
2. Calculate covariance matrix
3. Calculate eigenvalues and eigenvectors
4. Sort components by eigenvalues
5. Transform data into principal component space

### 6. Analyzed Explained Variance Ratio

Explained variance output:

```text
outputs/explained_variance.csv
```

Explained variance ratio tells how much information each principal component captures.

### 7. Created Transformed Dataset

Transformed dataset:

```text
outputs/transformed_wine_pca.csv
```

It includes:

- sample ID
- wine class
- PC1
- PC2
- PC3

### 8. Created Variance Plot

Variance plot:

```text
outputs/variance_plot.svg
```

This plot shows individual explained variance and cumulative variance.

### 9. Visualized Data In 2D

2D PCA visualization:

```text
outputs/pca_2d_visualization.svg
```

This uses PC1 and PC2 to show how wine classes separate in reduced dimensions.

## Key Analysis Summary

- PCA reduced 13 original features into principal components.
- PC1 captures the maximum variance.
- PC2 captures the next highest variance orthogonal to PC1.
- Explained variance ratio helps decide how many components are useful.
- 2D PCA visualization makes high-dimensional data easier to understand.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run PCA:

```bash
python pca_wine.py
```

Generated outputs:

```text
outputs/transformed_wine_pca.csv
outputs/explained_variance.csv
outputs/pca_components.csv
outputs/variance_plot.svg
outputs/pca_2d_visualization.svg
outputs/pca_model_summary.json
outputs/task11_pca_report.txt
```

## Interview Questions And Answers

### 1. What is dimensionality reduction?

Dimensionality reduction means reducing the number of input features while preserving as much useful information as possible.

Example:

If a dataset has 13 features, PCA can transform it into 2 or 3 principal components for visualization or simpler modeling.

Benefits:

- reduces complexity
- removes redundancy
- helps visualization
- can reduce noise
- can speed up model training

### 2. Why use PCA?

PCA is used to reduce high-dimensional data into fewer dimensions while preserving maximum variance.

Reasons to use PCA:

- visualize high-dimensional data in 2D or 3D
- reduce correlated features
- compress data
- reduce noise
- improve computational efficiency

In this task, PCA was used to transform 13 Wine dataset features into principal components and visualize samples using PC1 and PC2.

### 3. What is explained variance ratio?

Explained variance ratio tells how much of the dataset's variance is captured by each principal component.

Example:

If PC1 has explained variance ratio `0.50`, it means PC1 captures 50% of the total variance.

Cumulative explained variance helps decide how many components are needed.

### 4. Why do we scale data before PCA?

PCA depends on variance.

If features are on different scales, larger-scale features can dominate the principal components.

Scaling ensures each feature contributes fairly.

### 5. Are principal components original features?

No. Principal components are new transformed features.

Each principal component is a linear combination of the original features.

PC1 captures the most variance, PC2 captures the next most variance, and so on.

## Submission Notes

Create a new GitHub repository for Task 11 and upload:

- `README.md`
- `pca_wine.py`
- `requirements.txt`
- `data/wine.csv`
- `outputs/transformed_wine_pca.csv`
- `outputs/explained_variance.csv`
- `outputs/pca_components.csv`
- `outputs/variance_plot.svg`
- `outputs/pca_2d_visualization.svg`
- `outputs/pca_model_summary.json`
- `outputs/task11_pca_report.txt`

Then paste the GitHub repository link in the given Google Form.
