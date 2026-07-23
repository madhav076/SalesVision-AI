# FastAPI REST API Documentation

The **SalesVision AI** REST microservice provides production-ready JSON prediction endpoints, batch CSV inference, model metadata retrieval, and health probes.

## Base URL
Default local endpoint: `http://localhost:8000`

---

## Endpoints Specification

### 1. `GET /health`
Liveness and readiness probe checking model loading status.

**Response `200 OK`**:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "GradientBoostingRegressor",
  "version": "2.0.0"
}
```

---

### 2. `POST /predict`
Generates sales volume prediction for a single transaction.

**Request Body**:
```json
{
  "Transaction_ID": "TXN_100001",
  "Date": "2023-06-15",
  "Store_ID": "STR_101",
  "Store_Location": "Urban",
  "Product_ID": "PRD_1001",
  "Product_Category": "Electronics",
  "Customer_Segment": "VIP",
  "Unit_Price": 250.0,
  "Discount_Pct": 0.15,
  "Is_Promotion": 1,
  "Is_Holiday": 0
}
```

**Response `200 OK`**:
```json
{
  "status": "success",
  "transaction_id": "TXN_100001",
  "predicted_sales_volume": 412.50,
  "unit": "Volume / Revenue ($)",
  "message": "Single transaction prediction generated successfully"
}
```

---

### 3. `POST /predict-batch`
Generates predictions for a list of transaction objects.

---

### 4. `POST /upload-csv`
Multipart form upload of raw/un-preprocessed CSV file for batch predictions.

---

### 5. `GET /model-info`
Retrieves winning model metadata, $R^2$ cross-validation score, and best hyperparameters.
