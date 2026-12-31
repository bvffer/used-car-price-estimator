# Training results

Chosen model: **SVR** with `{'C': 10, 'epsilon': 0.03, 'gamma': 0.01}`

On 1,203 test cars it had never seen: average error $1,088, typical error 7.1%, 87% of cars within 20% of the real price, R² 0.953.

| Model | Cross-validation error | Test error | Test R² |
|---|---:|---:|---:|
| SVR | $1,121 | $1,088 | 0.953 |
| Kernel ridge | $1,190 | $1,116 | 0.951 |
| LightGBM | $1,239 | $1,180 | 0.929 |
| Histogram boosting | $1,281 | $1,215 | 0.934 |
| CatBoost | $1,320 | $1,259 | 0.937 |
| XGBoost | $1,340 | $1,324 | 0.934 |
| Neural network | $1,384 | $1,376 | 0.935 |
| Gradient boosting | $1,398 | $1,349 | 0.934 |
| Bayesian ridge | $1,402 | $1,370 | 0.922 |
| Ridge | $1,403 | $1,377 | 0.922 |
| Linear SVR | $1,421 | $1,368 | 0.911 |
| Huber regression | $1,451 | $1,392 | 0.909 |
| Linear regression | $1,482 | $1,427 | 0.902 |
| Extra trees | $1,504 | $1,384 | 0.921 |
| Bagged trees | $1,510 | $1,333 | 0.934 |
| Random forest | $1,517 | $1,396 | 0.927 |
| Elastic net | $1,537 | $1,580 | 0.895 |
| Lasso | $1,550 | $1,582 | 0.894 |
| AdaBoost | $1,589 | $1,522 | 0.929 |
| Nearest neighbors | $1,811 | $1,749 | 0.895 |
| Decision tree | $1,980 | $1,848 | 0.873 |
| Always the middle price | $6,391 | $6,663 | -0.145 |
