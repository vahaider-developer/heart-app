import joblib, sklearn, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
df = pd.read_csv(url, header=None, names=cols, na_values="?")
df = df.fillna(df.median())
df["num"] = (df["num"] > 0).astype(int)
df = pd.get_dummies(df, columns=["cp","restecg","slope","thal"], dtype=int)

X, Y = df.drop("num", axis=1), df["num"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

tf.random.set_seed(42)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, Y_train, epochs=50, batch_size=16, validation_split=0.2)
print("Test accuracy:", model.evaluate(X_test, Y_test)[1])

model.save("model.keras")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "columns.pkl")

# pin the versions used for training, so the server can load the files
with open("requirements.txt", "w") as f:
    f.write(f"flask\ngunicorn\ntensorflow-cpu=={tf.__version__}\nscikit-learn=={sklearn.__version__}\n"
            f"numpy=={np.__version__}\njoblib=={joblib.__version__}\n")
