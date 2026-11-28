# Spaceship Titanic Kaggle Competition

Binary classification pipeline predicting passenger transport status in Kaggle's Spaceship Titanic competition.

## Performance
- **Kaggle Accuracy:** Achieved **80.1% accuracy** with a hyperparameter-tuned Random Forest model.

## Methodology & Engineering
- **Binary Classification:** Formulated passenger survival and transport predictions with supervised ensemble learning.
- **Feature Engineering & Extraction:** Extracted deck, cabin number, and side from passenger cabin identifiers; created aggregate expense features across luxury amenities (RoomService, FoodCourt, ShoppingMall, Spa, VRDeck).
- **Advanced Preprocessing:** Handled missing data via median/mode imputation strategies tailored to group and cabin correlations; encoded categorical features via label encoding and one-hot encoding.
- **Model Tuning:** Grid search and cross-validation across tree depth, estimator counts, and splitting criteria.
