# NIFTY-50 Stock Price Prediction using ML & Deep Learning
This project explores time-series forecasting of the **NIFTY-50 index** (National Stock Exchange of India). It implements a comparative study between traditional Machine Learning (K-Nearest Neighbors) and various Deep Learning architectures (RNN, LSTM, GRU, and Bidirectional LSTM) to predict future stock "High" prices.

## 📊 Project Overview
The notebook processes 25 years of historical stock data to evaluate how different neural network architectures handle sequential data compared to standard regression models.



## 📂 Dataset
- **Source:** [Kaggle - NIFTY-50 25 Years Data](https://www.kaggle.com/datasets/ashishjangra27/nifty-50-25-yrs-data)
- **Timeframe:** 2000 – 2024
- **Target Feature:** \`High\` price

## ⚙️ Project Architecture

### 1. Data Preprocessing
The data is transformed into a supervised learning format using a **sliding window** (look-back) approach:
- **Window Sizes:** 30, 60, and 90 days.
- **Format:** The model uses previous "n" days of prices to predict the price for day "n+1".

### 2. Models Implemented
* **Machine Learning:**
    * \`K-Nearest Neighbors (KNN)\` Regressor
* **Deep Learning (TensorFlow/Keras):**
    * \`SimpleRNN\`: Standard recurrent units.
    * \`LSTM\` (Long Short-Term Memory): Designed to capture long-term dependencies.
    * \`GRU\` (Gated Recurrent Unit): A more efficient variation of LSTM.
    * \`Bidirectional LSTM\`: Processes data in both forward and backward directions for better context.

### 3. Training Strategy
- **Optimizer:** Adam
- **Loss Function:** Mean Squared Error (MSE)
- **Training Setup:** 10 Epochs with a Batch Size of 32.

## 📈 Evaluation
Models are compared using the following regression metrics:
* **MAE:** Mean Absolute Error
* **RMSE:** Root Mean Squared Error

## 🚀 Key Results
* **Best Performer:** In this specific implementation, **KNN** outperformed the Deep Learning models.
* **Deep Learning Observation:** The Deep Learning models (RNN, LSTM, etc.) showed high error rates in this initial run. This suggests that further optimization, such as **Feature Scaling** (MinMaxScaler) and longer training, is required to help the neural networks converge.

## 🛠️ Installation
To run the notebook, install the following dependencies:
```
pip install numpy pandas matplotlib scikit-learn tensorflow tqdm
```
