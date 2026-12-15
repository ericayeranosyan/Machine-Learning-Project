# Machine-Learning-Project: To Grant or Not to Grant: Deciding on Compensation Benefits
## Project Overview
This project explores the application of Machine Learning to support the decision-making process of the New York Workers' Compensation Board (WCB) by predicting workplace injury claim types.

Using historical workers' compensation claims data from 2020 to 2022, the objective was to develop a multiclass classification model capable of identifying different injury claim categories based on claimant, workplace, and claim-related information.

A major challenge throughout the project was the highly imbalanced nature of the target variable, with some injury categories significantly underrepresented. Several approaches were explored to address this issue, including feature selection, SMOTE oversampling, and hyperparameter optimization.

The final model was a tuned Gradient Boosting classifier, selected for its balance between predictive performance and generalization. Additionally, a web application was developed using Streamlit, allowing users to input claim information and obtain an injury type prediction.

The project combines exploratory data analysis, data preprocessing, feature engineering, multiclass classification, model evaluation, and application deployment.
