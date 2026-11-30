import sys
import xml.etree.ElementTree as ET
from SPARQLWrapper import SPARQLWrapper, JSON

ENDPOINT = "http://localhost:3030/zaguan/sparql"

def process_information_needs(xml_path, output_path):
    sparql = SPARQLWrapper(ENDPOINT)
    sparql.setReturnFormat(JSON)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    with open(output_path, "w", encoding="utf-8") as out_file:
        for need in root.findall(".//informationNeed"):
            need_id_elem = need.find("identifier")
            need_text_elem = need.find("text")

            if need_id_elem is None or need_text_elem is None:
                continue

            need_id = (need_id_elem.text or "").strip()
            sparql_query = (need_text_elem.text or "").strip()
            if not need_id or not sparql_query:
                continue

            sparql.setQuery(sparql_query)
            results = sparql.query().convert()

            for row in results["results"]["bindings"]:
                doc_uri = row.get("doc", {}).get("value")
                if doc_uri:
                    out_file.write(f"{need_id}\t{doc_uri}\n")

if __name__ == "__main__":
    query_file = "../queries"
    results_file = "semanticResults000.txt"
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "-infoNeeds":
            query_file = sys.argv[i + 1]
            i += 1
        elif sys.argv[i] == "-output":
            results_file = sys.argv[i + 1]
            i += 1
        i += 1

    process_information_needs(query_file, results_file)