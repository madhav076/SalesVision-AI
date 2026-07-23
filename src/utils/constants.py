"""
Constants module for Sales Prediction System.
Centralizes column names, target definitions, log paths, metric names, and model artifacts.
"""

# Primary Identifiers & Metadata Columns
COL_TRANSACTION_ID = "Transaction_ID"
COL_DATE = "Date"
COL_STORE_ID = "Store_ID"
COL_PRODUCT_ID = "Product_ID"

# Feature Columns
COL_STORE_LOCATION = "Store_Location"
COL_CATEGORY = "Product_Category"
COL_CUSTOMER_SEGMENT = "Customer_Segment"
COL_PRICE = "Unit_Price"
COL_DISCOUNT = "Discount_Pct"
COL_PROMOTION = "Is_Promotion"
COL_HOLIDAY = "Is_Holiday"

# Temporal Extracted Features
COL_YEAR = "Year"
COL_MONTH = "Month"
COL_DAY_OF_WEEK = "Day_Of_Week"
COL_IS_WEEKEND = "Is_Weekend"

# Target Variable
COL_SALES = "Sales_Volume"

# Lists of Features
CATEGORICAL_FEATURES = [
    COL_STORE_LOCATION,
    COL_CATEGORY,
    COL_CUSTOMER_SEGMENT,
]

NUMERICAL_FEATURES = [
    COL_PRICE,
    COL_DISCOUNT,
    COL_PROMOTION,
    COL_HOLIDAY,
    COL_YEAR,
    COL_MONTH,
    COL_DAY_OF_WEEK,
    COL_IS_WEEKEND,
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Valid Enum Values for Validation
VALID_STORE_LOCATIONS = ["Urban", "Suburban", "Rural"]
VALID_PRODUCT_CATEGORIES = ["Electronics", "Clothing", "Groceries", "Home & Kitchen", "Beauty & Care"]
VALID_CUSTOMER_SEGMENTS = ["Casual", "Regular", "VIP"]

# Artifact Filenames
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "encoder.pkl"
PIPELINE_FILE = "preprocessing_pipeline.pkl"
FEATURE_NAMES_FILE = "feature_names.json"
BEST_MODEL_FILE = "best_model.pkl"
MODEL_METADATA_FILE = "model_metadata.json"

# Log File Names
LOG_PIPELINE = "logs/pipeline.log"
LOG_VALIDATION = "logs/validation.log"
LOG_EDA = "logs/eda.log"
LOG_TRAINING = "logs/training.log"
LOG_MODEL_SELECTION = "logs/model_selection.log"
LOG_EVALUATION = "logs/evaluation.log"

DEFAULT_RANDOM_SEED = 42
