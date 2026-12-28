# rabtech-aiml-task3-feature-engineering-pipeline
Reusable, leak-free scikit-learn ColumnTransformer preprocessing pipeline on the German Credit Default Risk dataset with scaling, One-Hot/Target encoding, and correlation analysis — RabTech Academy AI/ML Internship Task 3.
# rabtech-aiml-task3-feature-engineering-pipeline

Reusable, leak-free scikit-learn `ColumnTransformer` preprocessing pipeline on the **German Credit Default Risk** (`credit-g`) dataset — **RabTech Academy AI/ML Internship Task 3**.

---

## Objective
Build a robust, leak-free machine learning preprocessing pipeline that handles missing value imputation, numerical scaling, categorical One-Hot Encoding, Target Encoding, and numerical correlation analysis.

---

## Dataset & Split
* **Dataset:** German Credit Default Risk (`credit-g` via `fetch_openml`)
* **Shape:** `1,000` rows × `20` features
* **Target Distribution:** `0` (Good) = **70.0%**, `1` (Bad / Default) = **30.0%**
* **Leakage Prevention:** Stratified **80/20 train/test split** (`800` train / `200` test) performed **strictly before** any imputation, scaling, encoding, or correlation analysis.

---

## Feature Engineering Pipeline (`ColumnTransformer`)

| Transformer | Columns | Steps |
| :--- | :--- | :--- |
| **`num`** | 7 numerical (`duration`, `credit_amount`, `installment_commitment`, `residence_since`, `age`, `existing_credits`, `num_dependents`) | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| **`ohe`** | 12 low-cardinality categorical (`checking_status`, `credit_history`, `savings_status`, `employment`, `personal_status`, `other_parties`, `property_magnitude`, `other_payment_plans`, `housing`, `job`, `own_telephone`, `foreign_worker`) | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` |
| **`tgt`** | 1 higher-cardinality categorical (`purpose`) | `SimpleImputer(strategy="most_frequent")` → `TargetEncoder(target_type="binary")` |

* **Transformed `X_train` shape:** `(800, 52)`
* **Correlation Analysis:** Heatmap computed strictly on the training split's numerical features.

---

## Test Set Evaluation (Balanced Logistic Regression)

| Metric | Value |
| :--- | :--- |
| **Accuracy** | `0.71` |
| **ROC-AUC** | `0.7875` |
| **PR-AUC** | `0.6122` |
| **Default (1) Recall** | `0.73` |
| **Default (1) Precision** | `0.52` |
| **Default (1) F1-Score** | `0.61` |
| **Good (0) Precision / Recall** | `0.86` / `0.71` |

---

## Files in This Repository
* `feature_engineering_pipeline.ipynb` — Complete Google Colab / Jupyter notebook with the preprocessing pipeline, correlation heatmap, and test evaluation.
* `README.md` — Pipeline documentation and results summary.
