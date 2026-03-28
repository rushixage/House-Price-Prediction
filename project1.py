from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

data = fetch_california_housing(as_frame=True)
df = data.frame
x = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]
x_train, x_test, y_train, y_test = train_test_split(
    x,y, test_size= 0.2, random_state=42
)
scaler = StandardScaler()
for k in [3,5,7,10,15,20]:
    model = KNeighborsRegressor(n_neighbors=k)
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    model.fit(x_train_scaled, y_train)
    pred = model.predict(x_test_scaled)
mse = mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)

print(df.head())
print(pred[:5])
print("MSE:", mse)
print("R2 Score:", r2)
