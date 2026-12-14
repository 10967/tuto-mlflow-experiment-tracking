
import numpy as np
import mlflow.sklearn

from utils_mlflow import load_config


# 1. Charger la configuration
cfg = load_config()


# 2. Construire l'URI du modele a partir de son alias
model_uri = (
    f"models:/{cfg['mlflow']['model_name']}"
    f"@{cfg['mlflow']['alias_prod']}"
)


# 3. Charger le modele depuis MLflow
model = mlflow.sklearn.load_model(model_uri)


# 4. Simuler une nouvelle observation
donnee = np.array([[5.1, 3.5, 1.4, 0.2]])


# 5. Effectuer la prediction
pred = model.predict(donnee)


print(
    f"Inference avec le modele "
    f"{cfg['mlflow']['alias_prod']} -> Classe : {pred[0]}"
)
