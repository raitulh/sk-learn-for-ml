# 1. Import
import numpy as np
import pandas as pd
# 2. Load dataset
from sklearn.datasets import load_iris
data = load_iris()
X = data.data
y = data.target
# 3. Train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 4. StandardScaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# 5. MinMaxScaler
from sklearn.preprocessing import MinMaxScaler
mm = MinMaxScaler()
X_train_mm = mm.fit_transform(X_train)
# 6. LabelEncoder
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(["cat", "dog", "cat"])
# 7. OneHotEncoder
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(sparse_output=False)
encoded = ohe.fit_transform([["red"], ["blue"], ["red"]])
# 8. SimpleImputer
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform([[1, np.nan], [3, 4], [np.nan, 6]])
# 9. PolynomialFeatures
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform([[1, 2], [3, 4]])
# 10. Logistic Regression
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)
# 11. Prediction
y_pred = model.predict(X_test_scaled)
# 12. Accuracy score
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, y_pred))
# 13. Confusion matrix
from sklearn.metrics import confusion_matrix
print(confusion_matrix(y_test, y_pred))
# 14. Classification report
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
# 15. KNN Classifier
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
# 16. Decision Tree Classifier
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
# 17. Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
# 18. SVM Classifier
from sklearn.svm import SVC
svc = SVC(kernel="linear")
svc.fit(X_train_scaled, y_train)
# 19. Naive Bayes
from sklearn.naive_bayes import GaussianNB
nb = GaussianNB()
nb.fit(X_train, y_train)
# 20. Gradient Boosting Classifier
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
# 21. AdaBoost Classifier
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(random_state=42)
ada.fit(X_train, y_train)
# 22. XGBoost-like alternative in sklearn: HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
hgb = HistGradientBoostingClassifier(random_state=42)
hgb.fit(X_train, y_train)
# 23. Linear Regression
from sklearn.linear_model import LinearRegression
Xr = np.array([[1], [2], [3], [4]])
yr = np.array([2, 4, 6, 8])
lr = LinearRegression()
lr.fit(Xr, yr)
# 24. Ridge Regression
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(Xr, yr)
# 25. Lasso Regression
from sklearn.linear_model import Lasso
lasso = Lasso(alpha=0.1)
lasso.fit(Xr, yr)
# 26. ElasticNet
from sklearn.linear_model import ElasticNet
enet = ElasticNet(alpha=0.1, l1_ratio=0.5)
enet.fit(Xr, yr)
# 27. Mean Absolute Error
from sklearn.metrics import mean_absolute_error
print(mean_absolute_error(yr, lr.predict(Xr)))
# 28. Mean Squared Error
from sklearn.metrics import mean_squared_error
print(mean_squared_error(yr, lr.predict(Xr)))
# 29. R2 Score
from sklearn.metrics import r2_score
print(r2_score(yr, lr.predict(Xr)))
# 30. KMeans Clustering
from sklearn.cluster import KMeans
km = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = km.fit_predict(X)
# 31. DBSCAN
from sklearn.cluster import DBSCAN
db = DBSCAN(eps=0.5, min_samples=5)
labels = db.fit_predict(X)
# 32. Agglomerative Clustering
from sklearn.cluster import AgglomerativeClustering
agg = AgglomerativeClustering(n_clusters=3)
labels = agg.fit_predict(X)
# 33. PCA
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_scaled)
# 34. Explained variance ratio
print(pca.explained_variance_ratio_)
# 35. Pipeline
from sklearn.pipeline import Pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])
pipe.fit(X_train, y_train)
# 36. Cross validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5)
print(scores.mean())
# 37. GridSearchCV
from sklearn.model_selection import GridSearchCV
params = {"model__C": [0.1, 1, 10]}
grid = GridSearchCV(pipe, param_grid=params, cv=5)
grid.fit(X_train, y_train)
# 38. RandomizedSearchCV
from sklearn.model_selection import RandomizedSearchCV
rand = RandomizedSearchCV(pipe, param_distributions=params, n_iter=3, cv=5, random_state=42)
rand.fit(X_train, y_train)
# 39. ShuffleSplit
from sklearn.model_selection import ShuffleSplit
ss = ShuffleSplit(n_splits=3, test_size=0.2, random_state=42)
# 40. StratifiedKFold
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# 41. Feature selection: SelectKBest
from sklearn.feature_selection import SelectKBest, f_classif
selector = SelectKBest(score_func=f_classif, k=2)
X_new = selector.fit_transform(X, y)
# 42. Feature selection: VarianceThreshold
from sklearn.feature_selection import VarianceThreshold
vt = VarianceThreshold(threshold=0.0)
X_vt = vt.fit_transform(X)
# 43. SelectFromModel
from sklearn.feature_selection import SelectFromModel
sfm = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
sfm.fit(X, y)
X_selected = sfm.transform(X)
# 44. Mutual information
from sklearn.feature_selection import mutual_info_classif
mi = mutual_info_classif(X, y)
print(mi)
# 45. ROC AUC
from sklearn.metrics import roc_auc_score
# binary classification example only
# 46. Precision
from sklearn.metrics import precision_score
# binary/multiclass depending on average parameter
# 47. Recall
from sklearn.metrics import recall_score
# 48. F1 Score
from sklearn.metrics import f1_score
# 49. Text vectorization: CountVectorizer
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
X_text = cv.fit_transform(["I love ML", "ML is powerful"])
# 50. Text vectorization: TfidfVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(["I love ML", "ML is powerful"])
