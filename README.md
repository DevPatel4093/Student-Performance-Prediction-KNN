# Student Academic Performance Prediction 🎓📊 Using K-Nearest Neighbors (KNN)

## 📌 Project Overview

The **Student Academic Performance Prediction Using K-Nearest Neighbors (KNN)** project aims to predict students' academic performance by applying the K-Nearest Neighbors (KNN) machine learning classification algorithm.

The system analyzes student-related academic information and predicts their final grade category as **A, B, C, D, or F**. The main objective is to use historical student data to identify possible academic performance patterns and support early identification of students who may need additional academic assistance.

This project demonstrates the application of supervised machine learning techniques to an educational problem.

## 🎯 Objectives

- Predict students' academic grade categories using the KNN algorithm.
- Analyze the relationship between student-related attributes and academic performance.
- Apply data preprocessing and feature scaling techniques.
- Evaluate the performance of the classification model using standard evaluation metrics.
- Demonstrate how machine learning can support academic performance analysis.

## 📂 Dataset Description

The project uses the **Students Performance Dataset Original.csv** dataset.

| Dataset Information | Details |
|---|---|
| Dataset name | Students Performance Dataset Original.csv |
| Total records | 5,000 |
| Total columns | 23 |
| Problem type | Supervised Learning |
| Machine learning task | Classification |
| Target variable | `Grade` |
| Grade categories | A, B, C, D, F |

The dataset contains student-related information and academic attributes that can be used to understand and predict academic performance.

The `Grade` column is used as the target variable. Identifying information such as student IDs, names, and email addresses is excluded from the selected model features.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning Algorithm:** K-Nearest Neighbors (KNN)
- **Libraries:**
  - Pandas – Data loading and manipulation
  - NumPy – Numerical operations
  - Scikit-learn – Model training, preprocessing and evaluation
  - Matplotlib – Data visualization
  - Seaborn – Statistical visualization

## ⚙️ Methodology

The project follows these major steps:

1. **Data Collection:** Load the student performance dataset.
2. **Data Preprocessing:** Inspect the dataset and prepare the data for machine learning.
3. **Feature Selection:** Select relevant student attributes for prediction and exclude unnecessary identifying information.
4. **Data Splitting:** Divide the dataset into training and testing sets using an 80:20 split.
5. **Feature Scaling:** Apply feature scaling because KNN relies on distance calculations.
6. **Model Training:** Train the KNN classification model using the training dataset.
7. **Prediction:** Predict the grade categories for the test data.
8. **Model Evaluation:** Evaluate the predictions using classification performance metrics.

## 🧠 Algorithm: K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised machine learning algorithm used for classification and regression tasks.

In this project, KNN is used to classify students into different grade categories based on their selected attributes.

The algorithm works by:

1. Calculating the distance between a new data point and existing training data points.
2. Identifying the K nearest neighbors.
3. Examining the grade categories of those neighbors.
4. Assigning the most frequently occurring grade category as the predicted result.

The project uses **Euclidean distance** to measure the distance between data points.

## 📊 Model Evaluation

The model's performance is evaluated using the following metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many positive predictions are correct for a particular class.
- **Recall:** Measures how effectively the model identifies actual instances of a particular class.
- **F1-Score:** Represents the balance between precision and recall.
- **Confusion Matrix:** Shows the correct and incorrect predictions for each grade category.

Cross-validation and experimentation with different K values can also be used to identify a suitable number of neighbors.

## 🚀 Installation and Execution

Follow these steps to run the project locally.

### 1. Navigate to the Project Directory

```bash
cd student-academic-performance-prediction-knn
```

### 2. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 3. Run the Project

```bash
python student_performance_knn.py
```

## 📁 Project Structure

```text
Student-Academic-Performance-Prediction-KNN/
│
├── app/
├── notebooks/
├── scripts/
├── src/
├── tests/
├── .gitignore
├── README.md
├── README_SYNTHETIC_DATASET.md
└── requirements.txt
```

### Directory Description

| Directory/File | Description |
|---|---|
| `app/` | Contains application-related files. |
| `notebooks/` | Contains Jupyter notebooks for data analysis and experimentation. |
| `scripts/` | Contains Python scripts used in the project. |
| `src/` | Contains the main source code of the project. |
| `tests/` | Contains files for testing project functionality. |
| `.gitignore` | Specifies files and directories Git should ignore. |
| `README.md` | Provides the main project documentation and instructions. |
| `README_SYNTHETIC_DATASET.md` | Provides documentation related to the synthetic dataset. |
| `requirements.txt` | Lists the Python libraries and dependencies required to run the project.

## 🌟 Applications

- Academic performance analysis
- Identification of students who may require academic support
- Educational data analysis
- Student performance classification
- Machine learning applications in education

## 🔮 Future Scope

- Experiment with additional machine learning classification algorithms.
- Improve prediction performance through feature selection and hyperparameter tuning.
- Evaluate the model on larger and more diverse student datasets.
- Develop an interactive application for student performance prediction.
- Explore the use of machine learning for early academic risk identification.

**If you find this project useful, consider giving the repository a ⭐ on GitHub!**
