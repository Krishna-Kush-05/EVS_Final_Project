# Urban Heat Island (UHI) Predictor for Indian Cities

An environmental monitoring and machine learning application that estimates **Urban Heat Island (UHI) severity** for selected Indian cities using live weather observations and environmental features.

The project combines real-time weather data with city-specific environmental parameters and an **XGBoost classification model** to provide an interactive UHI assessment through a Streamlit web application.

## Live Demo

**Web Application:**
https://uhi-predictor-evs-project.streamlit.app/

**GitHub Repository:**
https://github.com/Krishna-Kush-05/EVS_Final_Project

---

## Project Overview

The Urban Heat Island effect occurs when urban areas experience higher temperatures than their surrounding rural areas. Factors such as reduced vegetation, dense infrastructure, population concentration, energy consumption, and air quality can contribute to increased heat retention.

This project provides a simple way to explore UHI conditions for selected Indian cities by combining:

* Live urban and rural weather data
* Urban–rural temperature difference
* City-specific environmental parameters
* Machine learning-based severity classification
* An interactive web interface

The application retrieves current weather conditions using the **Open-Meteo API**, constructs the required feature set, and passes it to a trained XGBoost model.

---

## How It Works

The prediction pipeline follows these steps:

```text
User selects a city
        ↓
Load city-specific environmental data
        ↓
Fetch live urban weather data
        ↓
Fetch live rural weather data
        ↓
Calculate UHI intensity
        ↓
Build model input features
        ↓
XGBoost prediction
        ↓
Display UHI severity
```

### UHI Intensity

The application calculates UHI intensity as:

```text
UHI Intensity = Urban Temperature − Rural Temperature
```

For example, if the urban temperature is 32.5°C and the rural temperature is 29.8°C:

```text
UHI Intensity = 32.5 − 29.8 = 2.7°C
```

---

## Features Used

The model uses nine input features:

| Feature                 | Source             |
| ----------------------- | ------------------ |
| Temperature             | Open-Meteo         |
| Elevation               | City configuration |
| Population Density      | City configuration |
| Energy Consumption      | City configuration |
| Air Quality Index (AQI) | City configuration |
| Urban Greenness Ratio   | City configuration |
| Wind Speed              | Open-Meteo         |
| Humidity                | Open-Meteo         |
| Annual Rainfall         | City configuration |

Some environmental parameters are stored as city-specific configuration values, while weather-related variables are retrieved dynamically.

---

## Machine Learning Model

The project uses an **XGBoost Classifier** to classify UHI conditions into four categories.

The current model configuration is:

```python
XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
```

The trained model is stored at:

```text
model/uhi_model.pkl
```

### UHI Severity Classes

| Code | Severity | Meaning                     |
| ---: | -------- | --------------------------- |
|    0 | None     | No significant UHI severity |
|    1 | Mild     | Mild UHI conditions         |
|    2 | Moderate | Moderate UHI conditions     |
|    3 | Severe   | Severe UHI conditions       |

---

## Dataset and Training

The training dataset contains environmental and urban characteristics such as temperature, elevation, population density, energy consumption, AQI, urban greenness, wind speed, humidity, and rainfall.

The original dataset did not contain a UHI severity target. Therefore, target classes were generated using predefined environmental thresholds based mainly on temperature and urban greenness.

The current training rules are:

```python
if temperature >= 38 and greenness <= 20:
    severity = 3

elif temperature >= 34 and greenness <= 35:
    severity = 2

elif temperature >= 30 and greenness <= 50:
    severity = 1

else:
    severity = 0
```

The trained XGBoost model achieved an accuracy of **1.00** during the implemented evaluation.

However, because the labels are generated from predefined rules, this result should be interpreted as the model learning the defined classification scheme rather than as proof of independent real-world UHI prediction accuracy.

---

## Application

The Streamlit application provides:

* City selection
* Current urban temperature
* Current rural temperature
* UHI intensity
* Humidity
* Wind speed
* Environmental context
* Predicted UHI severity

The interface is designed to keep the prediction process simple while still showing the main environmental values used by the system.

---

## Project Structure

```text
EVS_Final_Project/
│
├── uhi-predictor/
│   ├── app.py
│   ├── config.py
│   ├── pipeline.py
│   ├── requirements.txt
│   ├── README.md
│   │
│   ├── data/
│   │   ├── urban_heat_island_dataset.csv
│   │   ├── preprocess.py
│   │   └── training_ready.csv
│   │
│   ├── model/
│   │   ├── train_model.py
│   │   └── uhi_model.pkl
│   │
│   ├── notebooks/
│   └── docs/
│
└── README.md
```

---

## Technology Stack

**Language**

* Python

**Data Processing**

* Pandas
* NumPy

**Machine Learning**

* XGBoost
* Scikit-learn

**Weather Data**

* Open-Meteo API
* Requests

**Web Application**

* Streamlit

**Visualization**

* Plotly

**Deployment**

* Streamlit Community Cloud

---

## Installation

### Clone the repository

```bash
git clone https://github.com/Krishna-Kush-05/EVS_Final_Project.git
cd EVS_Final_Project/uhi-predictor
```

### Create a virtual environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## Training the Model

To regenerate the processed training data:

```bash
python data/preprocess.py
```

To train the XGBoost model:

```bash
python model/train_model.py
```

The trained model will be saved as:

```text
model/uhi_model.pkl
```

---

## Limitations

This project is an academic prototype and currently has some limitations:

* Some environmental features are configured values rather than live measurements.
* Weather information depends on the Open-Meteo API.
* UHI severity labels are generated using predefined thresholds.
* The model has not been validated against an independent UHI observation dataset.
* The application currently focuses on severity classification rather than long-term forecasting.

These limitations can be addressed in future versions by incorporating more real-world measurements and independent datasets.

---

## Future Improvements

Possible extensions include:

* Integration of satellite-based land surface temperature
* Real-time vegetation/NDVI data
* GIS-based UHI maps
* Support for more Indian cities
* Historical UHI trend analysis
* Real-time environmental sensor data
* Independent UHI datasets for model validation
* Heat-risk alerts and notifications

---

## Team

### Team Tech Titans

| Member              | Contribution                                                                 |
| ------------------- | ---------------------------------------------------------------------------- |
| **Manmath Kornule** | System architecture, API integration, prediction pipeline and deployment     |
| **Krishna Kushwah** | Data preprocessing, feature engineering, XGBoost training and ML integration |
| **Gunjan**          | Streamlit frontend and application interface                                 |
| **Om**              | EDA, model evaluation and visualization                                      |

---

## Acknowledgements

* **Open-Meteo** for weather data
* **XGBoost** for the machine learning framework
* **Streamlit** for application deployment and interface

---

## Project

**Subject:** Environmental Science (EVS)
**Domain:** Environmental Monitoring and Machine Learning
**Project Type:** Academic Project
