## Duke STA-521 Earthquake Damage Prediction Project:
### Ensemble Learning Approach (Best Overall in The Class)
### Author: Shawn Mo
This is an overview of a machine learning project for predicting building damage severity from the 2015 Gorkha earthquake in Nepal using ensemble methods (XGBoost and LightGBM). 

- This model finally achieved the best misclassification rate and the best overall score in the whold class! (`QWK`: 0.628; `missclassification rate`: 0.248)

*Result updated on Dec 4th, 2025:*
<p align="center">
  <img src="fig/result.png" width="100%" />
</p>

## 1. Introduction

This project was completed as the final project for **STA 521 (Predictive Modelling & Statistical Learning)** at Duke University, independently developed by **Shawn Mo**. If you are interested in this work or have any questions, please contact: **xm89@duke.edu**.

### 1.1 Background

The 2015 Gorkha earthquake in Nepal represents one of the deadliest natural disasters in recent history, causing widespread destruction across the region. Understanding which buildings are susceptible to earthquake damage is paramount for developing effective disaster mitigation strategies and improving disaster preparedness.

<p align="center">
  <img src="fig/bg1.png" width="45%" />
  <img src="fig/bg2.jpg" width="45%" style="height: 177px; object-fit: cover;" />
</p>

<p align="center">
  <sub>Earthquake Map (Source: Britannica) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Damaged Buildings (Source: Wikipedia)</sub>
</p>

### 1.2 Data
The dataset comprises 200,000 labeled buildings (training) and 60,601 unlabeled buildings (test), collected by *Kathmandu Living Labs* and *the Central Bureau of Statistics* following the 2015 Gorkha earthquake. We have 3 types of the target (`damage_grade`):
- **Grade 1**: Low damage
- **Grade 2**: Moderate damage  
- **Grade 3**: Severe damage

Each building is characterized by 38 features including geographic identifiers (`geo_level_1/2/3_id` with 31/1,428/12,568 unique values respectively), structural attributes (`foundation_type`, `roof_type`, `ground_floor_type`, plan_configuration, and 11 binary superstructure material indicators), physical properties (`count_floors_pre_eq`, `age`, `area_percentage`, `height_percentage`), and socioeconomic indicators (`legal_ownership_status`, `count_families`, and 10 secondary use indicators). 
<p align="center">
  <img src="fig/damage_grade_dist.png" width="30%" />
  <img src="fig/damage_by_geo.png" width="30%"style="height: 152px; object-fit: cover;" />
  <img src="fig/corr.png" width="30%"style="height: 152px; object-fit: cover;" />
</p>

<p align="center">
  <sub>Imbalanced Target Distribution &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Geographical Heterogeneity &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Weak Feature Correlation</sub>
</p>

### 1.3 Project Goals
We need to use the training set to build a **multi-classification** model to predict the damage grade, so we use `raw misclassification rate` and `Quadratic Weighted Kappa` (QWK) as metrics:

**Raw Misclassification Rate:**

$$\text{Misclassification Rate} = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}(\hat{y}_i \neq y_i)$$

**Lower is better** (0 = perfect, 1 = worst)

**Quadratic Weighted Kappa (QWK):**

$$\kappa_w = 1 - \frac{O_w}{E_w}$$

where:

$$O_w = \sum_{i=1}^{K} \sum_{j=1}^{K} w_{ij} O'_{ij}, \quad E_w = \sum_{i=1}^{K} \sum_{j=1}^{K} w_{ij} E_{ij}$$

$$w_{ij} = \frac{(i-j)^2}{(K-1)^2}$$

**Higher is better**.

## 2. Data Preprocessing
<p align="center">
  <img src="fig/processing.jpg" width="100%" />
</p>
<p align="center">
  Data Preprocessing Pipeline
</p>
<p align="center">
  <img src="fig/encode.png" width="90%" />
</p>
<p align="center">
  Geo ID AutoEncoder
</p>

Raw features are categorized into three groups: ***numerical variables***(`age`, `area`, `height`, etc.), ***geographic identiffers***, and ***categorical variables***. For numerical, since there are no missing
values, I use them directly; for categorical, I one-hot encode them and generate dummies. 

Here’s where I do something unconventional: `geo_level_1` only
has 31 dimensions, so I treat it as a categorical variable. While `geo_level_2` and `geo_level_3` have 1,428 and 12,568 dimensions respectively, I use autoencoder to extract the key parts. I employ embedding layers (256 and 512 dimensions) followed by `ReLU` activation to learn a compact geographic representation, generating 16 ”meaningful” vectors from the hidden layer. After all these steps, I concat all the variables and get a ”clean” training and test set with 110 columns. For robustness,
I ramdomly use a 0.8-0.2 train-test split.

### 3. Model
<p align="center">
  <img src="fig/model.jpg" width="100%" />
</p>
<p align="center">
  Model Selection Pipeline
</p>

I use a ***"SELECT--TUNE--VOTE"*** pipeline here: firstly try different models with default parameters, then select the best and fine-tune the hyperparameters. To ensure robustness, I adopt different sets of hyperparameters to vote for the result.

| Model | Misclassification Rate | QWK |
|-------|------------------------|-----|
| Lasso | 0.3285 | 0.4728 |
| Ridge | 0.3286 | 0.4727 |
| Elastic Net | 0.3285 | 0.4728 |
| Random Forest | 0.3623 | 0.5406 |
| **XGBoost** | **0.2621** | **0.6053** |
| **LightGBM** | **0.2582** | **0.6066** |
| **Voting Ensemble** | **0.254** | **0.618** |

Notice that XGBoost and LightGBM achieve best results. Then I tune the parameters to get (XGB-1, XGB-2, LGBM-1, LGBM2) and use them to vote, better grades achieved!

### 4. Further Analysis
####  4.1 Feature Importance
<p align="center">
  <img src="fig/xgb_feature_importance.png" width="45%" />
  <img src="fig/lgbm_feature_importance.png" width="45%"  />
</p>

<p align="center">
  <sub>XGB Feature Importance &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; LGBM Feature Importance</sub>
</p>

Feature Importance Insights

- **XGBoost**: Emphasizes structural characteristics (`foundation_type`: 0.20 normalized gain)
- **LightGBM**: Prioritizes geographic features (`geo_level_1_id`: >0.5 normalized gain)
- This complementarity explains the ensemble's superior performance


#### 4.2 Confusion Matrices
<p align="center">
  <img src="fig/confusion_matrices.png"  />
</p>

| Model | Grade | Precision | Recall | F1-Score |
|-------|-------|-----------|--------|----------|
| **XGBoost** (Accuracy: 74.5%) | Low | 0.674 | 0.563 | 0.613 |
| | Moderate | 0.753 | 0.833 | 0.791 |
| | Severe | 0.746 | 0.647 | 0.693 |
| **LightGBM** (Accuracy: 74.6%) | Low | 0.682 | 0.559 | 0.614 |
| | Moderate | 0.757 | 0.840 | 0.796 |
| | Severe | 0.742 | 0.641 | 0.688 |


## Summary

1. **Gradient boosting methods substantially outperform linear models** (QWK 0.60+ vs. 0.47)
2. **Autoencoder successfully preserves spatial information** - compressed embeddings rank among top predictors
3. **Complementary feature prioritization** - XGBoost focuses on structure, LightGBM on geography
4. **Both models excel at moderate damage** (recall >83%) but struggle with extreme categories

## Limitations & Future Work

1. Generate theoretically meaningful interaction terms (e.g., `foundation_type × age`)
2. Incorporate external spatial data (`soil maps`, `seismic intensity`)
3. Implement hybrid framework (gradient boosting + linear models for interpretability)
4. Cross-validation with more computational resources


## References

1. Goda, K., et al. (2015). "The 2015 gorkha nepal earthquake: insights from earthquake damage survey." *Frontiers in Built Environment*, 1, 153814.

2. Ghimire, S., et al. (2022). "Testing machine learning models for seismic damage prediction at a regional scale using building-damage dataset compiled after the 2015 gorkha nepal earthquake." *Earthquake Spectra*, 38(4), 2970-2993.

