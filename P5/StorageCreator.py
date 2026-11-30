import sys
import time
import requests

FUSEKI_HOST = "http://localhost:3030"
DATASET_NAME = "zaguan"
AUTH = ("admin", "admin")

def create_and_load(conf_path, rdf_path):
    #borra si ya existia para reejecutar bien
    requests.delete(f"{FUSEKI_HOST}/$/datasets/{DATASET_NAME}", auth=AUTH)

    with open(conf_path, "rb") as f:
        res_create = requests.post(
            f"{FUSEKI_HOST}/$/datasets",
            files={"config": (conf_path, f, "text/turtle")},
            auth=AUTH
        )
    if res_create.status_code != 200:
        print(f"Error creando almacén: {res_create.status_code} - {res_create.text}")
        return

    time.sleep(2)

    with open(rdf_path, "rb") as f:
        res_load = requests.post(
            f"{FUSEKI_HOST}/{DATASET_NAME}/data",
            data=f,
            headers={"Content-Type": "text/turtle"},
            auth=AUTH
        )
    if res_load.status_code == 200:
        print(f"Colección '{rdf_path}' cargada correctamente en '{DATASET_NAME}'.")
    else:
        print(f"Error cargando RDF: {res_load.status_code} - {res_load.text}")

if __name__ == "__main__":
    conf_path = "config_zaguan.ttl"
    rdf_path = "coleccion.ttl"
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "-conf":
            conf_path = sys.argv[i + 1]
            i += 1
        elif sys.argv[i] == "-rdf":
            rdf_path = sys.argv[i + 1]
            i += 1
        i += 1

    create_and_load(conf_path, rdf_path)