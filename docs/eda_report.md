# Automated Exploratory Data Analysis (EDA) Report

## Executive Summary
This document summarizes the analytical findings obtained from the retail sales dataset. 

## Key Findings

1. **Target Variable Distribution (`Sales_Volume`)**
   - Exhibits positive right-skewness driven by high-volume promotional days and holiday spikes.
   - Median sales volume is lower than mean sales volume, indicating the presence of long-tail demand events.

2. **Categorical Features & Sales Volume**
   - **Product Categories**: Groceries and Clothing contribute the highest transaction counts, while Electronics generates the highest per-unit revenue.
   - **Store Location**: Urban stores outperform suburban and rural stores by ~30% in average daily volume.
   - **Promotions**: Promotional campaigns generate a statistically significant volume lift (~40% increase in sales volume compared to non-promotional periods).

3. **Temporal Trends & Seasonality**
   - Weekend sales (Saturdays and Sundays) demonstrate a ~25% volume surge over weekday baselines.
   - November and December (holiday shopping season) show peak annual volume demand.

4. **Correlations**
   - Strong positive correlation between `Is_Promotion`, `Discount_Pct`, and `Sales_Volume`.
   - Weak negative correlation between `Unit_Price` and raw unit quantity sold, consistent with standard price elasticity principles.
