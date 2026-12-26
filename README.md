# House Price Prediction

Predicting house prices from property features using linear regression — a supervised machine learning project by **Rejoice Dergyer Bulus**.

## Overview

This project builds a regression model that estimates a house's price from characteristics such as size, number of bedrooms and bathrooms, lot size, house age, distance to the city, parking spaces, floors, neighbourhood score, and whether the property has a pool or garden.

## Dataset

- **1,200 houses** after cleaning (1,201 rows before dropping one incomplete record), 13 columns
- Features: `Bedrooms`, `Bathrooms`, `House_Size_sqft`, `Lot_Size_sqft`, `House_Age_Years`, `Distance_to_City_km`, `Parking_Spaces`, `Floors`, `Neighborhood_Score`, `Has_Pool`, `Has_Garden`
- Target: `House_Price`
- Average house size in the data is about 2,639 sqft, with an average of 3.5 bedrooms and 2.8 bathrooms

> The dataset CSV is not included in this repository. To rerun the notebook, place the data file at `data/house_prices.csv`.

## Tools

- Python
- Pandas and NumPy for data handling
- Matplotlib for visualisation
- scikit-learn for modelling and evaluation

## Method

1. Loaded and explored the data (shape, data types, summary statistics, missing values)
2. Removed incomplete records with `dropna()`
3. Visualised the relationship between house size and price
4. Split the data into training and test sets (80/20, `random_state=42`)
5. Trained a `LinearRegression` model on the property features
6. Compared actual vs predicted prices on the test set
7. Evaluated the model with MAE, RMSE, and R², and inspected feature coefficients
8. Demonstrated prediction for a new house

## Evaluation

The notebook evaluates the model on the held-out test set using:

- **Mean Absolute Error (MAE)** — average prediction error in price units
- **Root Mean Squared Error (RMSE)** — penalises large errors more heavily
- **R² score** — proportion of price variation explained by the model

Run the notebook with the dataset in place to reproduce the metric values and coefficients.

## How to Run

```bash
pip install pandas numpy matplotlib scikit-learn
jupyter notebook house_price_prediction.ipynb
```

Place the dataset at `data/house_prices.csv` before running all cells.

## Author

**Rejoice Dergyer Bulus** — Machine Learning & Data Analyst  
[LinkedIn](https://www.linkedin.com/in/rejoice-bulus-41696a377/) · [GitHub](https://github.com/rejoice-bulus)
