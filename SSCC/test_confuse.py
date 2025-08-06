import numpy as np
from sklearn import metrics
from munkres import Munkres
from sklearn.metrics import silhouette_score

y_true=[2,1,0,1,2,0]
y_pred=[2,0,0,1,2,1]
c = metrics.confusion_matrix(y_true, y_pred, labels=[i for i in range(4)])
print(c)