# Indian Railways Train Schedule Analysis 🚆

**🌐 Live Demo:** [Indian Railways Explorer](https://indian-railways-ml.streamlit.app/)

A Data Science and Machine Learning project that analyzes Indian Railways train schedules to explore routes, distances, running times, speeds, and station activity.

## 📌 Project Overview

Uses the December 2017 Indian Railways dataset for data cleaning, EDA, feature engineering, and machine learning to classify trains into Special, Mail/Express, and Superfast categories.

## 🎯 Objectives

- Identify longest and shortest train routes.
- Find the busiest railway stations.
- Analyze train speeds and route distances.
- Study relationships between stops, distance, and running time.
- Predict train categories using ML algorithms.

## 📊 Dataset

- **Total Trains:** 577
- **Raw Records:** 10,222
- **Cleaned Records:** 10,220
- **Time Period:** December 2017

## 🛠️ Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, and Plotly.

## 🤖 Machine Learning Models

Five classification algorithms were used:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest
- Decision Tree

### Model Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Random Forest | 83.62% | 84.05% |
| Decision Tree | 74.14% | 74.33% |
| SVM | 68.10% | 68.24% |
| KNN | 66.38% | 64.23% |
| Logistic Regression | 60.34% | 61.01% |

**Best Model:** Random Forest Classifier.

## 📈 Key Findings

- Superfast trains have the highest average speed.
- Longer routes generally have more stops and running hours.
- Kalyan Junction is among the busiest stations.
- Random Forest achieved the best classification performance.

## 📂 Project Structure

```text
Indian-Railways-Train-Analysis/
├── app.py
├── project-code.py
├── train.csv
├── requirements.txt
├── README.md
└── PPT.pptx
```

## ▶️ How to Run

```bash
git clone <your-repository-link>
cd Indian-Railways-Train-Analysis
pip install -r requirements.txt
streamlit run app.py
```

Make sure `train.csv` is in the same folder as `app.py`.

## 🔮 Future Scope

- Real-time railway data integration.
- Train delay and arrival-time prediction.
- Analysis using updated railway datasets.

## 👨‍💻 Author

**Hari**  
B.Tech Computer Science and Engineering  
Lovely Professional University

---

⭐ If you like this project, consider giving the repository a star!
