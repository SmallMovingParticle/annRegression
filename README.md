# Estimated Salary Regression with an ANN

A Streamlit application that uses a TensorFlow neural network to estimate salary from account and demographic
features. Persisted encoders and a scaler keep inference aligned with the notebook's training pipeline.

<p>
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-ANN-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-preprocessing-F7931E?logo=scikitlearn&logoColor=white">
</p>

## Flow

1. `regression.ipynb` prepares data and trains the regression network.
2. `regression_model.h5` stores the trained model.
3. Saved label/one-hot encoders and `scaler.pkl` reproduce preprocessing during inference.
4. `regressionApp.py` collects inputs, preserves the scaler's feature order, and renders the estimate.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run regressionApp.py
```

The model and preprocessing files required by the demo remain tracked. TensorBoard logs, caches, and local
secrets are ignored.

> This is an educational regression demonstration. Its output should not be treated as compensation advice or
> used for employment decisions.
