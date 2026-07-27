# Google Play Store App Success & Installs Prediction 

This project implements a comprehensive Machine Learning pipeline to analyze Google Play Store applications and predict their download numbers (`Installs`) and ratings based on various app features.

## Project Workflow & Pipeline
1. **Data Preprocessing & Cleaning:**
   - Handled missing values and cleaned string characters in numerical columns (`Installs`, `Size`, `Price`).
   - Converted object types into appropriate numerical formats (`int64`, `float64`).
   - Extracted temporal features (`Update_Year`, `Update_Month`) from date columns and dropped high-cardinality noise variables (`App`, `Current Ver`, `Android Ver`).
2. **Feature Engineering & Encoding:**
   - Applied One-Hot Encoding to categorical variables (`Category`, `Type`, `Content Rating`, `Genres`), resulting in 163 optimized features.
3. **Model Training & Hyperparameter Tuning:**
   - Split the dataset into training and testing sets ($80/20$).
   - Standardized features using `StandardScaler`.
   - Evaluated and benchmarked multiple regression algorithms including **Random Forest**, **Gradient Boosting**, **XGBoost**, and **LightGBM**.
   - Performed hyperparameter tuning using `RandomizedSearchCV`.

## Model Performance Comparison

| Model | R2 Score | MSE (Mean Squared Error) |
| :--- | :--- | :--- |
| **LightGBM (Tuned)** | **0.9311** | **6.44E+14** |
| **Random Forest** | 0.9175 | 7.72E+14 |
| **XGBoost** | 0.9025 | 9.11E+14 |
| **Gradient Boosting** | 0.8783 | 1.13Q+15 |

*Winner:* **LightGBM** achieved the highest accuracy and performance on this tabular dataset.

## Technologies Used
* **Python**
* **Pandas & NumPy** (Data Manipulation)
* **Scikit-Learn** (Preprocessing, Metrics, Random Forest, Gradient Boosting)
* **XGBoost & LightGBM** (Advanced Gradient Boosting Regressors)
* **Seaborn & Matplotlib** (Data Visualization)
