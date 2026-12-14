
import sys
import mlflow
import mlflow.sklearn
import numpy as np


from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# 1. Charger les données
X, y = load_iris(return_X_y=True)

# 2. Séparer les données
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Récupérer les hyperparamètres
n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 10
max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 3

# 4. Définir l'expérience
mlflow.set_experiment("Atelier_Decouverte")

# 5. Activer l'autologging
mlflow.autolog(log_models=False)

# 6. Démarrer un Run
with mlflow.start_run():

    # Ajouter des métadonnées (Tags)
    mlflow.set_tag("auteur", "Malak")
    mlflow.set_tag("environnement", "dev")
    mlflow.set_tag("algorithme", "RandomForest")
    mlflow.set_tag("framework", "sklearn")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    # Entraînement
    clf.fit(X_train, y_train)

    # Évaluation
    predictions = clf.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    # Enregistrement dans le Model Registry
    mlflow.sklearn.log_model(
        clf,
        name="model_rf",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        registered_model_name="ClassifieurIris"
    )

    print(f"Accuracy : {acc:.4f}")
# --- Nouveauté: Chargement et Prédiction ---
print("\n Test de chargement du modèle depuis MLflow...")
# Charger la dernière version ("latest") du modèle depuis le registre
model_uri = "models:/ClassifieurIris/latest"
modele_charge = mlflow.sklearn.load_model(model_uri)
# Exemple d'une nouvelle observation (fleur avec 4 caractéristiques)
nouvelle_observation = np.array([[5.1, 3.5, 1.4, 0.2]])
# Calcul de la prédiction
prediction = modele_charge.predict(nouvelle_observation)
print(f" Classe prédite par le modèle rechargé: {prediction[0]}")

