
import yaml
import mlflow
from mlflow.tracking import MlflowClient


def load_config(config_path="config.yaml"):
    """Charge le fichier de configuration YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def promote_model_to_champion(model_name, alias="Champion"):
    """Associe un alias à la dernière version du modèle."""

    client = MlflowClient()

    latest_versions = client.get_latest_versions(model_name)

    if latest_versions:
        latest_version_num = latest_versions[-1].version

        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=latest_version_num
        )

        print(
            f"Modele {model_name} (v{latest_version_num}) "
            f"est desormais '{alias}' !"
        )
    else:
        print(f"Aucune version trouvee pour {model_name}")
