
import os
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Import de notre module personnalise
from utils_mlflow import load_config, promote_model_to_champion


# 1. Charger la configuration
cfg = load_config()


# 2. Preparer les donnees
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=cfg["data"]["test_size"],
    random_state=cfg["data"]["random_seed"]
)


# 3. Initialiser MLflow
mlflow.set_experiment(cfg["mlflow"]["experiment_name"])


# 4. Demarrer un Run
with mlflow.start_run():

    # Enregistrer les parametres YAML
    mlflow.log_params(cfg["data"])
    mlflow.log_params(cfg["model"])

    # Entrainement
    clf = RandomForestClassifier(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        random_state=cfg["data"]["random_seed"]
    )

    clf.fit(X_train, y_train)

    # Creer un graphique d'importance des variables
    plt.figure()

    plt.bar(
        range(X.shape[1]),
        clf.feature_importances_
    )

    plt.savefig("feature_importance.png")
    plt.close()

    # Enregistrer le graphique comme artefact MLflow
    mlflow.log_artifact("feature_importance.png")

    # Supprimer le fichier local temporaire
    os.remove("feature_importance.png")

    # Enregistrer le modele dans le Registry
    mlflow.sklearn.log_model(
    sk_model=clf,
    name="model_rf",
    registered_model_name=cfg["mlflow"]["model_name"],
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

    print("Entrainement et enregistrement termines.")


# 5. Promouvoir la derniere version au rang de Champion
promote_model_to_champion(
    model_name=cfg["mlflow"]["model_name"],
    alias=cfg["mlflow"]["alias_prod"]
)
