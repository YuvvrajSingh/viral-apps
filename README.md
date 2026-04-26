
```
viral-apps
├─ assets
│  ├─ apple_phase1.parquet
│  ├─ catboost_info
│  │  ├─ catboost_infolearn
│  │  │  └─ events.out.tfevents
│  │  ├─ catboost_training.json
│  │  ├─ learn_error.tsv
│  │  ├─ test
│  │  │  └─ events.out.tfevents
│  │  ├─ test_error.tsv
│  │  └─ time_left.tsv
│  ├─ gplay_phase1.parquet
│  ├─ inference_guide.txt
│  ├─ models
│  │  ├─ catboost_apple.cbm
│  │  ├─ catboost_gplay.cbm
│  │  ├─ lgbm_apple.txt
│  │  ├─ lgbm_gplay.txt
│  │  ├─ meta_scaler_apple.pkl
│  │  ├─ meta_scaler_gplay.pkl
│  │  ├─ preprocessing_apple.pkl
│  │  ├─ preprocessing_gplay.pkl
│  │  ├─ tfidf_svd_apple.pkl
│  │  ├─ tfidf_svd_gplay.pkl
│  │  ├─ xgb_apple.json
│  │  └─ xgb_gplay.json
│  ├─ phase1_metadata.json
│  ├─ phase2_metrics.json
│  ├─ shap_apple.csv
│  ├─ shap_gplay.csv
│  └─ viral-apps.ipynb
├─ docs
│  ├─ marketing
│  │  └─ landing-page-copy.md
│  ├─ product
│  │  ├─ agency-report-spec.md
│  │  ├─ feature-catalog.md
│  │  ├─ ideas-backlog.md
│  │  ├─ implementation-plan.md
│  │  └─ ui-ux-figma-handoff-4-weeks.md
│  └─ technical
│     ├─ backend
│     │  ├─ fastapi-backend-doc.md
│     │  └─ supabase-prisma-schema-doc.md
│     └─ frontend
│        └─ nextjs-frontend-doc.md
└─ README.md

```

============================================================
PHASE 1 COMPLETE — SUMMARY
============================================================

  Google Play
  ├─ Rows           :  2,312,837
  ├─ Features       :         35
  ├─ Primary target : Install_Tier (0–3)
  └─ Binary targets : Crossed_1M, Crossed_10M
 
  Apple Store
  ├─ Rows           :  1,230,375
  ├─ Features       :         31
  ├─ Primary target : Success_Tier (0–3) ← proxy via genre-relative reviews
  └─ Binary targets : High_Reach, Viral_Reach
 
  Output files
  ├─ assets/gplay_phase1.parquet
  ├─ assets/apple_phase1.parquet
  └─ assets/phase1_metadata.json
 
  ⚠️  PHASE 2 REMINDERS:
  ├─ Replace Dev_Median_Installs_Raw with proper OOF target encoding
  ├─ Replace Dev_Median_Proxy_Raw with proper OOF target encoding
  ├─ Apply stratified k-fold splits (imbalanced classes!)
  ├─ Add TF-IDF SVD (10 dims) on App Name
  └─ Encode categorical features with CatBoost native or OrdinalEncoder


============================================================
PHASE 2 COMPLETE — SUMMARY
============================================================

  ┌─── Google Play ────────────────────────────────────┐
  │  LightGBM OOF AUC : 0.9448                      │
  │  CatBoost OOF AUC : 0.9226                      │
  │  XGBoost  OOF AUC : 0.9332                      │
  │  Stacked  OOF AUC : 0.9303  ← final        │
  │  PR-AUC           : 0.4743                      │
  │  F1 macro         : 0.4723                      │
  └────────────────────────────────────────────────────┘
 
  ┌─── Apple Store ────────────────────────────────────┐
  │  LightGBM OOF AUC : 0.7852                      │
  │  CatBoost OOF AUC : 0.7658                      │
  │  XGBoost  OOF AUC : 0.7729                      │
  │  Stacked  OOF AUC : 0.7791  ← final        │
  │  PR-AUC           : 0.4923                      │
  │  F1 macro         : 0.4570                      │
  └────────────────────────────────────────────────────┘
 
  Saved artifacts in /kaggle/working/models/:
    model_gplay_meta.pt      ← PyTorch stacking layer
    model_apple_meta.pt      ← PyTorch stacking layer
    lgbm_gplay.txt           ← LightGBM base model
    lgbm_apple.txt
    catboost_gplay.cbm       ← CatBoost base model
    catboost_apple.cbm
    xgb_gplay.json           ← XGBoost base model
    xgb_apple.json
    meta_scaler_gplay.pkl    ← StandardScaler for meta-features
    meta_scaler_apple.pkl
    preprocessing_gplay.pkl  ← LabelEncoders + feature list
    preprocessing_apple.pkl
    tfidf_svd_gplay.pkl      ← TF-IDF + SVD transformers
    tfidf_svd_apple.pkl
 
  ⚠️  PHASE 3 REMINDERS:
    → Follow assets/inference_guide.txt exactly for prediction flow
    → MetaStackModel class must be defined before torch.load()
    → assets/shap_*.csv drives the "Why this score?" UI card
    → Report PR-AUC alongside ROC-AUC in README (class imbalance!)
