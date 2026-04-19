import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {
    'Area': [800, 1000, 1200, 1500, 900, 1100, 1300, 1600],
    'Bedrooms': [2, 3, 3, 4, 2, 3, 3, 4],
    'Age': [10, 8, 5, 2, 12, 7, 4, 1],
    'Price': [40, 50, 60, 80, 45, 55, 65, 85]
}

df = pd.DataFrame(data)

X = df[['Area', 'Bedrooms', 'Age']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

model = LinearRegression()
model.fit(X_train, y_train)

print("Prediction:", model.predict([[1200, 3, 5]]))
