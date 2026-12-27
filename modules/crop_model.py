"""Scikit-learn crop classification with leakage-safe preprocessing and CV search."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES=["N","P","K","temperature","humidity","ph","rainfall"]
CATEGORICAL_FEATURES=["soil_texture"]
FEATURES=NUMERIC_FEATURES+CATEGORICAL_FEATURES
TARGET="label"
MODEL_PATH=Path(__file__).resolve().parents[1]/"models"/"crop_recommendation_model.joblib"

def train_crop_model(dataframe=None,metadata=None):
    if dataframe is None:
        from api_client import run_csv_pipeline_via_api
        dataframe,metadata=run_csv_pipeline_via_api()
    df=dataframe.copy().dropna(subset=[TARGET])
    X=df[FEATURES].copy()
    X["soil_texture"]=X["soil_texture"].astype(object).where(pd.notna(X["soil_texture"]),float("nan"))
    y=df[TARGET].astype(str)
    if y.nunique()<2: raise ValueError("At least two crop classes are required.")
    min_class=int(y.value_counts().min())
    if min_class<3: raise ValueError("At least three examples per class are needed for 3-fold stratified CV.")
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median"))])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep=ColumnTransformer([("numeric",numeric,NUMERIC_FEATURES),("categorical",categorical,CATEGORICAL_FEATURES)])
    base=Pipeline([("preprocess",prep),("classifier",RandomForestClassifier(random_state=42,class_weight="balanced",n_jobs=-1))])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    grid={"classifier__n_estimators":[150,300],"classifier__max_depth":[None,20],"classifier__min_samples_split":[2,5]}
    search=GridSearchCV(base,param_grid=grid,scoring="f1_weighted",cv=cv,n_jobs=-1,refit=True,return_train_score=True)
    search.fit(X_train,y_train)
    best=search.best_estimator_
    predictions=best.predict(X_test)
    precision,recall,f1,_=precision_recall_fscore_support(y_test,predictions,average="weighted",zero_division=0)
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(best,MODEL_PATH)
    # Demonstrate persistence: reload the exact saved preprocessing + estimator pipeline.
    reloaded=joblib.load(MODEL_PATH)
    reloaded_predictions=reloaded.predict(X_test)
    metrics={
      "accuracy":float(accuracy_score(y_test,reloaded_predictions)),
      "precision_weighted":float(precision),"recall_weighted":float(recall),"f1_weighted":float(f1),
      "train_rows":int(len(X_train)),"test_rows":int(len(X_test)),"features":FEATURES,
      "classes":sorted(y.unique().tolist()),"report":classification_report(y_test,reloaded_predictions,output_dict=True,zero_division=0),
      "confusion_matrix":confusion_matrix(y_test,reloaded_predictions,labels=sorted(y.unique())).tolist(),
      "source":(metadata or {}).get("source","Phase 1 FastAPI cleaned CSV"),
      "clean_rows":int(len(df)),"cv_best_f1_weighted":float(search.best_score_),
      "best_params":search.best_params_,"cv_folds":3,"candidate_combinations":8,"total_fits":24,
      "baseline_test_accuracy":float(accuracy_score(y_test,RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=-1).fit(
          # Baseline is reported as a reference only; the tuned pipeline is the selected persisted model.
          reloaded.named_steps["preprocess"].fit_transform(X_train),y_train
      ).predict(reloaded.named_steps["preprocess"].transform(X_test)))) if False else None,
      "saved_model":str(MODEL_PATH),"reloaded_from_joblib":True
    }
    return reloaded,metrics,df

def predict_crop(model,values):
    row=pd.DataFrame([values],columns=FEATURES)
    probs=model.predict_proba(row)[0]
    classes=model.named_steps["classifier"].classes_
    ranked=sorted(zip(classes,probs),key=lambda x:x[1],reverse=True)
    return [{"crop":str(name),"confidence":float(score)} for name,score in ranked[:5]]
