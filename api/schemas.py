"""
Pydantic Schemas & Data Validation for Sales Prediction FastAPI.
Enforces type constraints, non-negative bounds, enum values, and field formats.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator

class SalesPredictionRequest(BaseModel):
    """Schema for single transaction prediction request."""
    Transaction_ID: Optional[str] = Field(default="TXN_100001", description="Unique transaction ID")
    Date: Optional[str] = Field(default="2023-06-15", description="Transaction date (YYYY-MM-DD)")
    Store_ID: Optional[str] = Field(default="STR_101", description="Store branch ID")
    Store_Location: str = Field(..., description="Store location: Urban, Suburban, Rural")
    Product_ID: Optional[str] = Field(default="PRD_1001", description="Product ID")
    Product_Category: str = Field(..., description="Category: Electronics, Clothing, Groceries, Home & Kitchen, Beauty & Care")
    Customer_Segment: str = Field(..., description="Segment: Casual, Regular, VIP")
    Unit_Price: float = Field(..., gt=0.0, description="Price per unit ($)")
    Discount_Pct: float = Field(default=0.0, ge=0.0, le=1.0, description="Discount percentage (0.0 to 1.0)")
    Is_Promotion: int = Field(default=0, ge=0, le=1, description="1 if promotional campaign active, 0 otherwise")
    Is_Holiday: int = Field(default=0, ge=0, le=1, description="1 if holiday period, 0 otherwise")

    @field_validator("Store_Location")
    def validate_store_location(cls, v: str) -> str:
        valid_locs = ["Urban", "Suburban", "Rural"]
        if v not in valid_locs:
            raise ValueError(f"Invalid Store_Location '{v}'. Must be one of {valid_locs}")
        return v

    @field_validator("Product_Category")
    def validate_category(cls, v: str) -> str:
        valid_cats = ["Electronics", "Clothing", "Groceries", "Home & Kitchen", "Beauty & Care"]
        if v not in valid_cats:
            raise ValueError(f"Invalid Product_Category '{v}'. Must be one of {valid_cats}")
        return v

    @field_validator("Customer_Segment")
    def validate_segment(cls, v: str) -> str:
        valid_segs = ["Casual", "Regular", "VIP"]
        if v not in valid_segs:
            raise ValueError(f"Invalid Customer_Segment '{v}'. Must be one of {valid_segs}")
        return v


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction request containing list of records."""
    records: List[SalesPredictionRequest]


class SalesPredictionResponse(BaseModel):
    """Schema for single prediction response."""
    status: str = "success"
    transaction_id: Optional[str] = None
    predicted_sales_volume: float
    unit: str = "Volume / Revenue ($)"
    message: str = "Sales prediction calculated successfully"


class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction response."""
    status: str = "success"
    total_records: int
    predictions: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Schema for health probe response."""
    status: str = "healthy"
    model_loaded: bool
    model_name: str
    version: str = "2.0.0"


class ModelInfoResponse(BaseModel):
    """Schema for model metadata response."""
    model_name: str
    cross_validation_score: float
    feature_count: int
    best_parameters: str
    metrics: Dict[str, float]
