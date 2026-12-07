import pandas as pd, numpy as np, joblib, sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
df = pd.read_csv("/mnt/user-data/uploads/Alloy_Strength_Synthetic.csv")
F = ["temperature_C","duration_h","composition_pct"]; y = df["tensile_strength_MPa"]
Xtr,Xte,ytr,yte = train_test_split(df[F],y,test_size=0.2,random_state=42)
def mk(d):
    s=[("scaler",StandardScaler())]
    if d>1: s.append(("poly",PolynomialFeatures(d,include_bias=False)))
    return Pipeline(s+[("reg",LinearRegression())])
res={}
for d in range(1,6):
    res[d]=-cross_val_score(mk(d),Xtr,ytr,cv=5,scoring="neg_root_mean_squared_error").mean()
    print(d,round(res[d],2))
best=min(res,key=res.get); m=mk(best).fit(Xtr,ytr); p=m.predict(Xte)
print("best",best,"test MAE",mean_absolute_error(yte,p),"RMSE",mean_squared_error(yte,p)**.5,"R2",r2_score(yte,p))
print(m.predict(pd.DataFrame([[240,4,3]],columns=F)))
joblib.dump(m,"alloy_strength_best_model.joblib"); print(sklearn.__version__)
