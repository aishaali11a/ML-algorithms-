# -*- coding: utf-8 -*-
"""
Created on Sun Apr 27 22:46:25 2025

@author: aisha
"""
# المكتبات
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# لقراءة ملف الداتا
data = pd.read_csv(r'C:\Users\aisha\عايشة\ML-Prpject\KaggleV2-May-2016.csv')
# لعرض أول خمس صفوف للتعرف على شكل البيانات
print(data.head())
# لعرض معلومات عامة عن البيانات
print(data.info())
# لعرض وصف إحصائي مختصر
print(data.describe())
# لتحقق من وجود بيانات ناقصة
print(data.isnull().sum())
#1. Visualize the data
# رسم توزيع الأعمار
plt.figure(figsize=(8,5))
sns.histplot(data['Age'], kde=True, bins=30)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()
# رسم عداد الحضور مقابل الغياب
plt.figure(figsize=(5,5))
sns.countplot(x='No-show', data=data)
plt.title('No-show Count (0 = Showed up, 1 = No-show)')
plt.xlabel('No-show')
plt.ylabel('Count')
plt.show()
# رسم العلاقة بين الجنس والحضور
plt.figure(figsize=(6,5))
sns.countplot(x='Gender', hue='No-show', data=data)
plt.title('Gender vs No-show')
plt.xlabel('Gender (0 = Female, 1 = Male)')
plt.ylabel('Count')
plt.legend(title='No-show')
plt.show()
#2. Preproessing

# 1. تحويل الأعمدة ScheduledDay و AppointmentDay إلى نوع تاريخ
data['ScheduledDay'] = pd.to_datetime(data['ScheduledDay'])
data['AppointmentDay'] = pd.to_datetime(data['AppointmentDay'])

# 2. إنشاء أعمدة جديدة (اختياري) : فرق الأيام بين الحجز والموعد
data['WaitingDays'] = (data['AppointmentDay'] - data['ScheduledDay']).dt.days

# أحياناً بعض الأخطاء تدخل waitingdays تكون سالبة، نعالجها
data['WaitingDays'] = data['WaitingDays'].apply(lambda x: x if x >= 0 else 0)

# 3. ترميز الأعمدة النصية:
# ترميز Gender: F → 0 ، M → 1
data['Gender'] = data['Gender'].map({'F': 0, 'M': 1})

# ترميز No-show: No → 0 , Yes → 1
data['No-show'] = data['No-show'].map({'No': 0, 'Yes': 1})

# 4. حذف الأعمدة اللي مالها علاقة مباشرة بالنمذجة
data = data.drop(['PatientId', 'AppointmentID', 'ScheduledDay', 'AppointmentDay', 'Neighbourhood'], axis=1)

# 5. التأكد من الداتا الجديدة
print(data.head())
print(data.info())

#3. preprocessing data(train and test)
from sklearn.model_selection import train_test_split
import os

# 1. تحديد X و Y
X = data.drop('No-show', axis=1)  # المدخلات
Y = data['No-show']              # الهدف

# 2. تقسيم البيانات (80% تدريب - 20% اختبار)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# 3. إنشاء مجلد الحفظ (preprocessed data)
os.makedirs('data/preprocessed data', exist_ok=True)

# 4. حفظ الملفات في CSV
X_train.to_csv('data/preprocessed data/X.csv', index=False)
X_test.to_csv('data/preprocessed data/X_test.csv', index=False)
Y_train.to_csv('data/preprocessed data/Y.csv', index=False)
Y_test.to_csv('data/preprocessed data/Y_test.csv', index=False)

print("تم حفظ ملفات المعالجة بنجاح! ")

#4. Normalization\ Standrdization (Scalling)
# استدعاء المكتبات
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 1. Standardization 

standard_scaler = StandardScaler()

# نطبق Standardization على بيانات التدريب
X_train_std = standard_scaler.fit_transform(X_train)

# نطبق نفس التحويل على بيانات الاختبار
X_test_std = standard_scaler.transform(X_test)

print(" Standardization جاهز (لـ SVM).")

# 2. Normalization

minmax_scaler = MinMaxScaler()

# نطبق Normalization على بيانات التدريب
X_train_norm = minmax_scaler.fit_transform(X_train)

# نطبق نفس التحويل على بيانات الاختبار
X_test_norm = minmax_scaler.transform(X_test)

print(" Normalization جاهز (لـ ANN).")

#Create Results Folder
os.makedirs('data/Results', exist_ok=True)

#5. Train Models, Predict and Save Results

#1 Decision Tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, Y_train)
y_pred_dt = dt_model.predict(X_test)
pd.DataFrame(y_pred_dt).to_csv('data/Results/predictions_DT_model.csv', index=False)
dt_accuracy = accuracy_score(Y_test, y_pred_dt)
print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")

# 2. Random Forest
from sklearn.ensemble import RandomForestClassifier  
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, Y_train)
y_pred_rf = rf_model.predict(X_test)
pd.DataFrame(y_pred_rf).to_csv('data/Results/predictions_RF_model.csv', index=False)
rf_accuracy = accuracy_score(Y_test, y_pred_rf)
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

# 3. SVM (Support Vector Machine)
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_std, Y_train)
y_pred_svm = svm_model.predict(X_test_std)
pd.DataFrame(y_pred_svm).to_csv('data/Results/predictions_SVM_model.csv', index=False)
svm_accuracy = accuracy_score(Y_test, y_pred_svm)
print(f"SVM Accuracy: {svm_accuracy:.4f}")


# 4. K-Nearest Neighbors
from sklearn.neighbors import KNeighborsClassifier
knn_model = KNeighborsClassifier()
knn_model.fit(X_train_std, Y_train)
y_pred_knn = knn_model.predict(X_test_std)
pd.DataFrame(y_pred_knn).to_csv('data/Results/predictions_KNN_model.csv', index=False)
knn_accuracy = accuracy_score(Y_test, y_pred_knn)
print(f"KNN Accuracy: {knn_accuracy:.4f}")

# 5. Naive Bayes
from sklearn.naive_bayes import GaussianNB 
nb_model = GaussianNB()
nb_model.fit(X_train_std, Y_train)
y_pred_nb = nb_model.predict(X_test_std)
pd.DataFrame(y_pred_nb).to_csv('data/Results/predictions_NB_model.csv', index=False)
nb_accuracy = accuracy_score(Y_test, y_pred_nb)
print(f"Naive Bayes Accuracy: {nb_accuracy:.4f}")

# 6. Artificial Neural Network (ANN)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
ann_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
ann_model.fit(X_train_norm, Y_train)
y_pred_ann = ann_model.predict(X_test_norm)
pd.DataFrame(y_pred_ann).to_csv('data/Results/predictions_ANN_model.csv', index=False)
ann_accuracy = accuracy_score(Y_test, y_pred_ann)
print(f"ANN Accuracy: {ann_accuracy:.4f}")

#6. Figure 
import matplotlib.pyplot as plt
models = ['Decision Tree', 'Random Forest', 'SVM', 'KNN', 'Naive Bayes', 'ANN']
accuracy = [0.7667, 0.7657, 0.7972, 0.7667, 0.7706, 0.7989]
plt.figure(figsize=(10,6))
plt.bar(models, accuracy, color='skyblue')
plt.title('Accuracy of Different Models', fontsize=16)
plt.xlabel('Models', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.show()

#7. Confusion Matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["No-show", "Show"], yticklabels=["No-show", "Show"])
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.show()
plot_confusion_matrix(Y_test, y_pred_dt, "Decision Tree")
plot_confusion_matrix(Y_test, y_pred_rf, "Random Forest")
plot_confusion_matrix(Y_test, y_pred_svm, "SVM")
plot_confusion_matrix(Y_test, y_pred_knn, "KNN")
plot_confusion_matrix(Y_test, y_pred_nb, "Naive Bayes")
plot_confusion_matrix(Y_test, y_pred_ann, "ANN")

#8. Figure using Seaborn
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

data = pd.DataFrame({'Model': models, 'Accuracy': accuracy})
plt.figure(figsize=(10,6))
sns.barplot(x='Model', y='Accuracy', data=data, palette='coolwarm')
plt.title('Model Accuracy Comparison', fontsize=16)
plt.xlabel('Models', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.show()




