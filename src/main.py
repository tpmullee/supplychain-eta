import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
# Synthetic ETA: distance + hour + DOW -> duration (sec)
np.random.seed(0)
N=1000
X = np.c_[np.random.uniform(0.5,20,N), np.random.randint(0,24,N), np.random.randint(0,7,N)]
y = (X[:,0]*180 + (X[:,1]//7)*60 + (X[:,2]*30) + np.random.normal(0,60,N))  # toy formula
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
m = RandomForestRegressor(n_estimators=200, random_state=42).fit(Xtr,ytr)
pred = m.predict(Xte)
print("MAE (sec):", round(mean_absolute_error(yte,pred),1))
