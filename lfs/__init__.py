"""Label-free model selection under distribution shift (TabPFN vs CatBoost)."""

# The two roles every scenario is about. "tfm" is the tabular foundation model
# (TabPFN in the real runs); "gbdt" is the gradient-boosted tree model (CatBoost).
TFM = "tfm"
GBDT = "gbdt"
ROLES = (TFM, GBDT)
