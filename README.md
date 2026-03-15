# Stock Price Prediction Using RNNs

A deep learning project that predicts future stock prices using historical time-series data from four technology companies: **IBM (IBM)**, **Google (GOOGL)**, **Amazon (AMZN)**, and **Microsoft (MSFT)**.

## Overview
This project explores how **Recurrent Neural Networks (RNNs)** can be used for stock price forecasting. Since stock prices are sequential in nature, RNN-based models are well suited to learn temporal dependencies from historical price movements.

Instead of modeling a single company in isolation, this notebook combines stock data from four companies in the same sector to capture broader market behavior and sector-level sentiment.

## Objective
Given a fixed window of historical stock prices for IBM, Google, Amazon, and Microsoft, predict the next stock price value after that window.

## Business Value
Accurate stock forecasting can support:
- trend analysis and market monitoring
- data-driven investment research
- comparison of deep learning approaches for time-series prediction
- understanding of cross-company movement within the technology sector

## Dataset
The project uses four CSV files containing historical stock data for:
- AMZN
- GOOGL
- IBM
- MSFT

Typical fields in the raw files include market attributes such as date, open, high, low, close, adjusted close, and volume. For modeling, the notebook primarily uses **Date** and **Close** price information.

## Project Workflow
1. **Data Loading and Aggregation**
   - Load stock data for all four companies
   - Convert dates into time-series format
   - Merge datasets into a combined dataframe

2. **Data Cleaning**
   - Identify and handle missing values

3. **Exploratory Data Analysis**
   - Analyze stock trading volume distributions
   - Plot volume trends over time
   - Study feature correlations
   - Inspect rolling averages and rolling standard deviation for window-size selection

4. **Data Preparation for RNNs**
   - Create sliding windows for supervised learning
   - Scale data using MinMaxScaler
   - Split into train, validation, and test sets

5. **Model Building**
   - Build and tune a **Simple RNN** model
   - Build and tune an **Advanced RNN** model using **LSTM/GRU-style recurrent layers**
   - Use **Keras Tuner (Hyperband)** for hyperparameter search

6. **Model Evaluation**
   - Evaluate model performance using:
     - MAE
     - MSE
     - RMSE
     - R² Score
   - Compare actual vs predicted values
   - Plot residuals and training history

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Keras Tuner
- ta (technical analysis library)

## Key Features
- Multi-company time-series aggregation
- Sliding-window sequence generation
- Data scaling and train/validation/test preparation
- Simple RNN and advanced recurrent model experimentation
- Hyperparameter tuning with Hyperband
- Visual comparison of actual vs predicted stock prices

## Notebook Structure
- **Section 1:** Data Loading, Aggregation, EDA, and Preprocessing
- **Section 2:** Simple RNN and Advanced RNN models
- **Section 3:** Optional multi-target prediction experiments
- **Section 4:** Final conclusions and insights

## How to Run
1. Place the four stock CSV files in the working directory.
2. Open the notebook in Jupyter Notebook or Google Colab.
3. Install dependencies if needed:
   ```bash
   pip install keras-tuner ta
   ```
4. Run the notebook cells in sequence.

## Expected Output
The notebook produces:
- cleaned and merged stock datasets
- windowed training, validation, and test sequences
- tuned RNN models
- prediction plots
- evaluation metrics for model comparison
- residual and training-history visualizations

## Possible Improvements
- add external macroeconomic or sentiment features
- use multivariate forecasting with open/high/low/volume features
- experiment with Transformer-based time-series models
- apply walk-forward validation for more realistic forecasting
- compare with baseline statistical models such as ARIMA/Prophet

## Author
Prepared as part of a deep learning assignment on stock price prediction using RNNs.
