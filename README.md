# Heart Disease Prediction Using Machine Learning

**[Live Demo](https://ishank-model-evaluation.vercel.app/)** | [Database health](https://ishank-model-evaluation.vercel.app/api/health) | [Sample evaluation](https://ishank-model-evaluation.vercel.app/api/evaluation?percent=50)

Move the threshold slider to compare aggregate counts, accuracy, precision and recall on a held-out set of 61 examples. The public application provides no individual predictions. It is an educational model evaluation.

## Next-stage engineering plan

[Engineering roadmap](ROADMAP.md) · Planned work in delivery order

1. Check threshold integrity and display undefined metrics clearly.
2. Publish a minimal, read-only evaluation bundle through CI.
3. Report split variation and API latency alongside point estimates.
4. Add an accessible two-threshold comparison.

## Run the production service locally

Use Python 3.11 in a virtual environment. From the repository root, run these commands with a fresh release directory.

```sh
python -m pip install -r requirements-app.txt -r evaluation/requirements.txt
python -m unittest discover -s evaluation -v
python evaluation/prepare_release.py ../evaluation-release
python -m uvicorn main:app --app-dir ../evaluation-release
```

Open [localhost](http://127.0.0.1:8000/). Deploy only the generated directory to Vercel. Its FastAPI service queries an immutable SQLite database of 19 confusion matrices and split sizes. The release excludes the CSV, notebook and trained model. To update results, rebuild from the training environment and redeploy. The health endpoint checks the row count and split totals. The evaluation endpoint accepts multiples of five from 5 to 95.

## Reproduce the offline demo

In a Python 3.11 virtual environment, run the following from the project root. The app uses pandas, scikit-learn, joblib and Streamlit. No environment variables or external services are required.

```sh
python -m pip install -r requirements-app.txt
python train.py
python -m unittest -v test_training
python -m http.server 8000 --bind 127.0.0.1 --directory demo
```

Visit [localhost](http://127.0.0.1:8000/). The script drops exact duplicates, then stratifies 302 unique rows into 241 training and 61 test examples with seed 42. A scaler and logistic regression are fitted on the training set. The offline demo uses only `demo/index.html` and aggregate `demo/counts.json`. The test set is small and repeatedly viewing its metrics is exploratory. It cannot establish clinical validity.

To try a fictional example locally, run `python -m streamlit run app.py` after training. Only load a checkpoint you generated yourself. The trained pipeline is ignored by Git. The original notebook and its broader environment are separate from the app setup.

## Overview

This project aims to predict the likelihood of heart disease in patients using machine learning techniques and clinical health indicators.

The project follows a complete machine learning workflow including:

* Data Exploration and Visualization
* Data Preprocessing
* Feature Analysis
* Model Training and Evaluation
* Model Comparison
* Model Deployment Preparation

---

## Dataset Information

The dataset contains clinical information collected from patients and includes:

| Feature  | Description                       |
| -------- | --------------------------------- |
| age      | Age of patient                    |
| sex      | Gender (0 = Female, 1 = Male)     |
| cp       | Chest pain type                   |
| trestbps | Resting blood pressure            |
| chol     | Serum cholesterol                 |
| fbs      | Fasting blood sugar               |
| restecg  | Resting ECG results               |
| thalach  | Maximum heart rate achieved       |
| exang    | Exercise induced angina           |
| oldpeak  | ST depression induced by exercise |
| slope    | Slope of peak exercise ST segment |
| ca       | Number of major vessels           |
| thal     | Thalassemia                       |
| target   | Presence of heart disease         |

### Dataset Statistics

* Total Records: 1,025
* Features: 13
* Target Variable: Heart Disease Presence
* Missing Values: 0
* Duplicate Records Identified: 723

---

## Exploratory Data Analysis

The following analyses were performed:

* Target Class Distribution
* Age Distribution Analysis
* Age vs Heart Disease
* Gender vs Heart Disease
* Chest Pain Type Analysis
* Cholesterol Distribution
* Maximum Heart Rate Analysis
* Pairwise Feature Relationships
* Correlation Heatmap

These visualizations helped identify relationships between clinical features and heart disease outcomes.

---

## Machine Learning Models Evaluated

The following classification algorithms were trained and compared:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. Random Forest Classifier
4. XGBoost Classifier

---

## Notebook and model lab

The notebook explores multiple classifiers. The reproducible demo uses logistic regression and reports the confusion matrix for thresholds from 5% through 95%. Scores refer to the dataset labels and do not estimate individual health risk.

## Container release

Run `SOURCE_HASH=$(sha256sum heart.csv | cut -d" " -f1) docker compose up --build --wait evaluation` from a POSIX shell in the repository root. The authorized input is a BuildKit secret at build time. The digest invalidates cached aggregates when the input changes. With a manual hash, rebuild using `docker compose build --no-cache evaluation` on every change. Open http://localhost:8000/api/health. The read-only service exposes only aggregate statistics. CI checks the complete runtime file list and exercises the HTTP API.

Push and pull requests run CI in GitHub Actions. To publish from the default branch, protect the production environment with reviewers, set VERCEL_TOKEN as a secret and VERCEL_ORG_ID and VERCEL_PROJECT_ID as environment variables, then manually dispatch Verify release. This builds a fresh allowlisted directory and checks Vercel preview health before production. Keep the client and SQLite catalog together. If a prediction or health probe fails, use Vercel rollback to restore the previous deployment.
