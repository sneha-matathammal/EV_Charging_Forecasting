\# EV Charging Energy Forecasting



A machine learning project that predicts electric vehicle (EV) charging energy consumption using historical charging behavior and session information.



The project includes a Streamlit dashboard that generates energy predictions using a trained Random Forest Regression model.



\## Project Overview



The objective is to estimate the energy (in kWh) an electric vehicle may consume during a charging session based on information available at plug-in time.



The application uses historical user behavior, charging patterns, and time-based features to generate predictions.



\## Features



\- Predicts EV charging energy consumption in kWh.

\- Uses a trained Random Forest Regression model for live predictions.

\- Provides a Streamlit interactive dashboard.

\- Displays user charging insights and charging-site insights.

\- Shows recent charging history.

\- Includes energy consumption analysis.

\- Compares Random Forest and LSTM models.



\## Machine Learning Models



Two models were developed and evaluated:



1\. \*\*Random Forest Regressor\*\* – Selected for live dashboard predictions.

2\. \*\*Long Short-Term Memory (LSTM)\*\* – Developed as a comparison model.



\### Validation Results



| Metric | Random Forest | LSTM |

|---|---:|---:|

| MAE (kWh) | 3.4374 | 3.6254 |

| RMSE (kWh) | 5.6259 | 5.6081 |

| R² Score | 0.4404 | 0.4439 |

| Within 3 kWh | 65.59% | 62.75% |



Random Forest achieved a lower validation MAE and was selected for live predictions. LSTM achieved slightly better RMSE and R² scores.



\*These are validation results, not test-set performance claims.\*



\## Technologies Used



\- Python 3.10

\- Streamlit

\- Pandas

\- NumPy

\- Scikit-learn

\- TensorFlow / Keras

\- Joblib

\- SciPy



\## Project Structure



```text

EV\_Charging\_Forecasting/

│

├── app/

│   ├── app.py

│   ├── prediction\_service.py

│   ├── predictor.py

│   └── test files

│

├── data/

│   └── ev\_charging.csv

│

├── models/

│   ├── ev\_charging\_random\_forest.pkl

│   ├── ev\_charging\_lstm.keras

│   └── preprocessing files

│

├── results/

│   └── model evaluation results

│

├── src/

│   └── data processing, feature engineering,

│       training and evaluation scripts

│

├── .gitignore

└── requirements.txt

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/sneha-matathammal/EV\_Charging\_Forecasting.git

cd EV\_Charging\_Forecasting

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



\### 3. Activate the environment



Windows:



```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Run the Streamlit application



```bash

streamlit run app/app.py

```



The dashboard will open in your browser, usually at:



`http://localhost:8501`



\## Model Prediction



The dashboard accepts user and charging-time information and generates an estimated energy consumption value in kWh using the trained Random Forest model.



Predictions are estimates and may differ from actual charging energy consumption.



\## Future Improvements



\- Improve prediction accuracy through additional feature engineering.

\- Explore additional machine learning models.

\- Deploy the dashboard for public access.

\- Improve model generalization using additional charging-session data.



\## Author



\*\*Sneha M\*\*



GitHub: \[sneha-matathammal](https://github.com/sneha-matathammal)



