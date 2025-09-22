import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score,roc_curve,classification_report

Dataset = pd.read_csv('sonar data.csv',header= None)
x = Dataset.drop(Dataset.columns[-1],axis =1)
y = Dataset.iloc[:,-1]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size =0.2,random_state=40)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train,y_train)

y_pred = knn.predict(x_test)
acc = accuracy_score(y_pred,y_test)

print("Accuracy:",accuracy_score(y_pred,y_test))
print("classification report:",classification_report(y_pred,y_test))

plt.figure(figsize=(4,4))
plt.bar(['KNN Model Accuracy'], [acc], color='green')
plt.ylim(0,1)
plt.ylabel("accuracy")

plt.title("Model accuracy")
plt.show()