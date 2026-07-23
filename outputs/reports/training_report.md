# Machine Learning Training & Evaluation Summary Report

## Winner Model: **Gradient Boosting**

- **Cross Validation Score ($R^2$)**: 0.1558
- **Test $R^2$ Score**: 0.1679
- **Test RMSE**: 51.1973
- **Test MAE**: 19.8611
- **Hyperparameters**: `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 100}`

## Complete Model Leaderboard

| Rank | Model Name | CV R² | Test R² | RMSE | MAE | MAPE |
|---|---|---|---|---|---|---|
| 1 | Gradient Boosting | 0.1558 | 0.1679 | 51.1973 | 19.8611 | 0.4692 |
| 2 | Linear Regression | 0.1459 | 0.1614 | 51.3975 | 20.8415 | 0.4881 |
| 3 | Ridge Regression | 0.1459 | 0.1614 | 51.3975 | 20.8295 | 0.4882 |
| 4 | ElasticNet | 0.1459 | 0.1614 | 51.3976 | 20.8258 | 0.4882 |
| 5 | Lasso Regression | 0.1459 | 0.1614 | 51.3979 | 20.8382 | 0.4881 |
| 6 | Decision Tree | 0.0985 | 0.1107 | 52.9272 | 22.4833 | 0.5413 |
| 7 | Random Forest | 0.0967 | 0.1125 | 52.8759 | 22.0217 | 0.5124 |
| 8 | Extra Trees | 0.0909 | 0.1223 | 52.5819 | 21.4554 | 0.5004 |
| 9 | AdaBoost | 0.0818 | 0.0802 | 53.8296 | 25.8748 | 0.6850 |

## Production Deployment Recommendations

1. Deploy the serialized model instance located at `saved_models/best_model.pkl` along with `preprocessing_pipeline.pkl`.
2. Monitor input features for domain boundary shifts using `src/data/validator.py` before passing data to inference pipeline.
3. Re-tune model hyperparameters quarterly or upon significant seasonal retail volume shifts.