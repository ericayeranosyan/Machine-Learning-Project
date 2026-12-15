# Machine-Learning-Project: To Grant or Not to Grant: Deciding on Compensation Benefits
## Project Overview
This project explores the application of Machine Learning to support the decision-making process of the New York Workers' Compensation Board (WCB) by predicting workplace injury claim types.

Using historical workers' compensation claims data from 2020 to 2022, the objective was to develop a multiclass classification model capable of identifying different injury claim categories based on claimant, workplace, and claim-related information.

A major challenge throughout the project was the highly imbalanced nature of the target variable, with some injury categories significantly underrepresented. Several approaches were explored to address this issue, including feature selection, SMOTE oversampling, and hyperparameter optimization.

The final model was a tuned Gradient Boosting classifier, selected for its balance between predictive performance and generalization. Additionally, a web application was developed using Streamlit, allowing users to input claim information and obtain an injury type prediction.

The project combines exploratory data analysis, data preprocessing, feature engineering, multiclass classification, model evaluation, and application deployment.

## Methodology

The project followed several stages:

1. **Exploratory Data Analysis (EDA):** Investigated the dataset, identified data quality issues, explored feature distributions, and analyzed the target variable's class imbalance.
2. **Data Preprocessing:** Handled duplicates, missing values, inconsistencies, and outliers. Applied feature engineering, categorical encoding, and Min-Max scaling.
3. **Feature Selection:** Combined statistical and model-based approaches, including Chi-Squared tests, Spearman correlation, Recursive Feature Elimination (RFE), and Lasso.
4. **Model Development:** Compared seven classification algorithms: Logistic Regression, Gaussian Naive Bayes, Decision Tree, K-Nearest Neighbors, Gradient Boosting, Random Forest, and Neural Networks.
5. **Model Optimization:** Applied SMOTE and hyperparameter tuning using Grid Search and Randomized Search.
6. **Model Evaluation:** Assessed model performance using Macro F1-Score, accuracy, class-level metrics, and confusion matrices.
7. **Deployment:** Developed an interactive Streamlit application to simulate real-world claim injury type predictions.

## Results & Key Findings

- **Model Selection:** Evaluated seven classification algorithms and selected a tuned Gradient Boosting model based on its validation performance and generalization capabilities.
- **Class Imbalance:** Identified severe class imbalance as the main obstacle to accurately predicting minority injury categories.
- **SMOTE:** Tested synthetic oversampling, which improved some minority-class predictions but also increased overfitting.
- **Hyperparameter Tuning:** Compared Grid Search and Randomized Search approaches to optimize model performance and reduce overfitting.
- **Additional Feature Engineering:** Investigated whether predicting the *Agreement Reached* variable could improve injury type classification, resulting in only a marginal Macro F1-Score increase from 0.447 to 0.449.
- **Streamlit Application:** Developed an interactive application to demonstrate how the selected model could be used in a practical claim prediction scenario.

**Main Takeaway:** The project highlights the challenges of multiclass classification with highly imbalanced datasets and the importance of balancing predictive performance with model generalization.

## Running the Application

The project includes a Streamlit web application that allows users to input workers' compensation claim information and receive a predicted injury claim type.

### Prerequisites
- Python 3.x
- pip

### Installation & Setup

1. Download or clone the repository.
2. Extract the deployment (ML app.zip) folder.
3. Open a terminal in the application directory.
4. Install the required dependencies:

```bash
pip install -r requirements.txt
```

5. Launch the Streamlit application:

```bash
streamlit run app.py
```

6. Open the local URL displayed in the terminal to access the application.

**Note:** The application relies on the pre-trained model and preprocessing pickle files included in the deployment folder.
