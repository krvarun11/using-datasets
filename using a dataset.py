import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

dataset = pd.read_csv(r"C:/Users/CSECY-47/Downloads/placement.csv")

X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=0)

regressor = LinearRegression()
regressor.fit(X_train, Y_train)

print("Intercept:", regressor.intercept_)
print("Coefficient:", regressor.coef_)

pred_y = regressor.predict([[10.5]])
print("Predicted salary for 10.5 years experience:", pred_y[0])

print("Train Score:", regressor.score(X_train, Y_train))
print("Test Score:", regressor.score(X_test, Y_test))

plt.figure(dpi=300)
plt.scatter(X_train, Y_train, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')
plt.title('Salary vs Experience (Training Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

plt.figure(dpi=300)
plt.scatter(X_test, Y_test, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')  # regression line
plt.title('Salary vs Experience (Test Set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()
