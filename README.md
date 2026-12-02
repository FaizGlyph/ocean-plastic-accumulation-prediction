
# Ocean Plastic Accumulation Zone Prediction Model

### Machine Learning-Based Prediction and GIS Visualization

**Mini Project – CSE7102**  
B.Tech Computer Science and Engineering  
Presidency University, Bengaluru

---

## Project Overview

Ocean plastic pollution is influenced by environmental and oceanographic conditions, including wind, waves and ocean currents. However, historical plastic observations are limited to specific locations and sampling dates.

This project develops a machine-learning-based framework to estimate marine plastic concentration across a defined North Pacific Ocean study region. It combines historical plastic observations with environmental and oceanographic data and presents the resulting predictions through an interactive GIS-based interface called **OceanTrace**.

The project compares multiple regression models and uses Support Vector Regression (SVR) as the final selected model based on the evaluated results.

The system is a research prototype. It estimates plastic concentration from environmental features and does not directly detect plastic using satellite imagery or provide real-time monitoring.

## Project Objectives

- Integrate historical marine plastic observations with environmental and oceanographic datasets.
- Prepare a machine-learning dataset through spatial and temporal data matching.
- Engineer relevant environmental features for model training.
- Train and compare multiple regression algorithms.
- Evaluate model performance using spatial cross-validation.
- Generate predictions across a geographical grid.
- Analyse prediction support and identify extrapolation-prone areas.
- Visualize prediction results through an interactive GIS interface.

## Dataset and Study Region

### Historical Plastic Observations

The project uses **614 historical marine plastic observations**.

| Attribute | Description |
|---|---|
| Observation period | 27 July 2015 – 4 December 2019 |
| Latitude range | 25.1401°N – 40.98115°N |
| Longitude range | 156.4°W – 130.0122°W |
| Sampling method | Manta net |
| Target variable | Plastic concentration |
| Measurement unit | Pieces/m³ |

### Environmental Data Sources

**1. ERA5 Reanalysis Data**

ERA5 provides environmental variables related to wind and wave conditions:

- 10-metre u-component of wind
- 10-metre v-component of wind
- Mean wave direction
- Mean wave period
- Significant wave height

**2. Copernicus Marine GLOBCURRENT Data**

Ocean current information is incorporated through:

- Zonal current component
- Meridional current component

These environmental datasets are matched with historical plastic observations using their spatial and temporal information.

## Data Processing and Feature Engineering

The environmental variables are integrated with the historical plastic observations to construct the final machine-learning dataset.

Feature engineering includes:

- Wind speed calculation
- Ocean current speed calculation
- Extraction of the observation month
- Integration of latitude and longitude

The final dataset contains:

- **614 observations**
- **17 columns in total**
- **12 model input features**
- **1 target variable**

### Model Input Features

1. Wind u-component
2. Wind v-component
3. Wind speed
4. Wave direction
5. Wave period
6. Significant wave height
7. Current u-component
8. Current v-component
9. Current speed
10. Month
11. Latitude
12. Longitude

**Target variable:** Plastic concentration (pieces/m³).

## Machine Learning Models

Four regression algorithms were implemented and compared:

1. Random Forest Regression
2. Gradient Boosting Regression
3. Extra Trees Regression
4. Support Vector Regression (SVR)

The models were evaluated to identify the most suitable approach for estimating plastic concentration from the available environmental and geographical features.

**SVR was selected as the final model** based on its comparative performance in the recorded spatial validation results.

## Model Evaluation

A five-fold spatial cross-validation approach was used to evaluate geographic generalization.

The study region was divided into geographical blocks of **2° × 2°**. GroupKFold validation was used to reduce the risk of nearby geographical observations appearing in both training and validation sets.

The evaluation metrics were:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and observed concentrations. Lower values indicate better performance.
- **R² Score:** Measures how well the model explains variation in the target variable. Higher values indicate better performance.

### Model Comparison Results

| Model | Mean MAE | Mean R² |
|---|---:|---:|
| Support Vector Regression (SVR) | 2.5516 | 0.1558 |
| Extra Trees | 2.6049 | 0.1224 |
| Random Forest | 2.7195 | -0.0939 |
| Gradient Boosting | 2.8361 | -0.0603 |

SVR achieved the lowest recorded MAE and the highest R² among the four evaluated models.

The results also indicate that the model's predictive performance is limited. The R² value should not be interpreted as prediction accuracy.

## Spatial Prediction

The selected model was applied to a geographical prediction grid containing **6,615 locations** within the study region.

For each grid location, the model estimates plastic concentration using the corresponding geographical and environmental input features.

The resulting predictions are used to visualize the spatial distribution of estimated marine plastic concentration.

These values are model-generated estimates and are not direct measurements of plastic at every prediction location.

## Prediction-Support Analysis

A prediction-support diagnostic was developed to indicate how closely prediction locations correspond to the geographical and environmental conditions represented in the training dataset.

The 6,615 prediction locations are classified into three categories:

| Category | Grid Points | Percentage |
|---|---:|---:|
| Supported | 3,869 | 58.49% |
| Caution | 1,776 | 26.85% |
| Extrapolation | 970 | 14.66% |

- **Supported:** Locations relatively close to the training data in geographical and environmental conditions.
- **Caution:** Locations with a greater difference from the conditions represented in the training data.
- **Extrapolation:** Locations with substantial geographical or environmental differences from the training data.

These categories are diagnostic indicators. They are not calibrated statistical confidence probabilities or guarantees of prediction accuracy.

## OceanTrace – GIS Visualization Interface

OceanTrace is the interactive interface developed to present the model outputs and project analysis.

The interface includes four main sections:

### 1. Prediction Map
Displays the estimated plastic concentration across the study region using an interactive geographical map.

### 2. Model Analysis
Presents model evaluation information and analysis of the prediction results.

### 3. Methodology
Explains the project workflow, data sources, preprocessing, feature engineering and modelling approach.

### 4. Model Comparison
Presents the comparative performance of the four regression models using MAE and R² metrics.

The interface supports map interaction, including zooming and panning, to explore the geographical prediction results.

## System Architecture and Technologies

### Machine Learning and Data Processing

- Python
- Pandas
- NumPy
- xarray
- scikit-learn
- Joblib

### GIS and Visualization

- Folium
- Leaflet
- React-Leaflet

### Frontend Development

- React 19
- Vite
- JavaScript
- HTML
- CSS

### Development Tools

- Git
- GitHub
- Visual Studio Code

## Repository Structure

```text
ocean-plastic-accumulation-prediction/
│
├── data/
├── frontend/
├── model/
├── model_comparison/
│
├── build_ml_dataset.py
├── svr.py
├── extra_trees.py
├── random_forest.py
├── gradient_boosting.py
├── compare_all_models.py
├── train_model.py
├── generate_map_data.py
├── create_map.py
├── create_map_support.py
├── prediction_support.py
├── prediction_support_final.py
├── feature_space_support.py
├── spatial_cv.py
├── spatial_cv_diagnostic.py
├── support_error_validation.py
├── validate_svr_support.py
├── plot_spatial_blocks.py
│
└── README.md
```

The repository also contains supporting scripts and files for model evaluation, prediction generation and GIS visualization.

## Project Limitations

- The model is trained using a limited set of 614 historical observations.
- Predictions are limited to the defined North Pacific study region.
- Model performance under spatial validation remains limited.
- Predictions at locations with environmental or geographical conditions outside the training data require caution.
- The generated prediction map is based on a specified environmental input date and is not a live forecast.
- The system does not directly detect plastic through satellite imagery.
- The project does not simulate the complete physical movement and transport of ocean plastic.
- Prediction-support categories do not represent statistical confidence probabilities.

## Future Scope

- Incorporate a larger and more geographically diverse collection of plastic observations.
- Explore additional environmental and oceanographic variables.
- Improve model generalization and predictive performance.
- Perform independent validation using additional observation datasets.
- Extend the geographical coverage of the prediction framework.
- Further improve the GIS interface and visualization capabilities.

## Conclusion

The Ocean Plastic Accumulation Zone Prediction Model demonstrates how machine learning and GIS visualization can be combined to estimate and explore marine plastic concentration patterns.

By integrating historical plastic observations with environmental and oceanographic data, comparing regression models, and analysing prediction support, the project provides an exploratory framework for studying potential ocean plastic accumulation patterns.

---

**Project:** Ocean Plastic Accumulation Zone Prediction Model  
**Application Interface:** OceanTrace  
**Course:** CSE7102 – Mini Project  
**Institution:** Presidency University, Bengaluru
