#Step 1: Load and Explore the dataset 
import pandas as pd
# to display all the columns of the dataset and we use none to put no limit for columns to display it
pd.set_option('display.max_columns' , None)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics  import accuracy_score , classification_report
from sklearn.preprocessing import StandardScaler


osi = pd.read_csv('online_shoppers_intention.csv') #, nrows=2500)
osi = pd.get_dummies(osi , drop_first=True)
print(osi.head())
print(osi.shape)

#step 2: seprate features(x) from labels(y)

x = osi.drop("Revenue" , axis = 1)
y = osi["Revenue"]

print(x.shape)
print(y.shape)

x_train, x_test , y_train ,y_test = train_test_split(
    x , y , test_size=0.3 , random_state=48
)

print(x_train.shape , y_train.shape)
print(x_test.shape , y_test.shape)

#step 3: train a model using the trained model

scalar =StandardScaler()
x_train = scalar.fit_transform(x_train)
x_test = scalar.fit_transform(x_test)
model = LogisticRegression()
model.fit(x_train , y_train)

# to compare if the model understand the dataset or he memorized it only 
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

# if the two results have a high gap it mean the model doesn't understand the dataset instead he memorized it only  

print(f"Train Accuracy: {accuracy_score(y_train, y_train_pred):.2%}")
print(f"Test Accuracy:  {accuracy_score(y_test, y_test_pred):.2%}")
print(classification_report(y_test, y_test_pred))

#step 4: test the model

y_pred = model.predict(x_test)
print(accuracy_score(y_test ,y_pred))
