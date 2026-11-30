import os
import re
import sys
import xml.etree.ElementTree as ET
from rdflib import Graph, URIRef, Literal, Namespace
from rdflib.namespace import RDF, XSD

ZAG = Namespace("http://unizar.es/zaguan#")
VALID_TYPES = {"TAZ-TFG", "TAZ-TFM", "TAZ-PFC", "TESIS"}

class SemanticGenerator:
    def __init__(self):
        self.g = Graph()
        self.g.bind("zag", ZAG)
        #sets para que no haya duplicdos
        self.personas = {}
        self.materias = {}
        self.entidades = {}

    def _get_or_create(self, cache, text, folder, rdf_class, name_prop):
        key = text.strip()
        if key not in cache:
            uri = URIRef(f"http://unizar.es/zaguan/{folder}/{len(cache) + 1}")
            self.g.add((uri, RDF.type, rdf_class))
            self.g.add((uri, name_prop, Literal(key, datatype=XSD.string)))
            cache[key] = uri
        return cache[key]

    def parse_folder(self, docs_folder):
        if os.path.exists(docs_folder):
            for file in sorted(os.listdir(docs_folder)):
                if file.endswith(".xml"):
                    self.parse_xml_doc(os.path.join(docs_folder, file))

    def parse_xml_doc(self, file_path):
        try:
            root = ET.parse(file_path).getroot()
        except Exception as e:
            print(f"Error procesando {file_path}: {e}")
            return

        def get_tag_list(tag_name):
            return [
                elem.text.strip()
                for elem in root.findall(f".//{{*}}{tag_name}")
                if elem.text and elem.text.strip()
            ]

        identifiers = get_tag_list("identifier")
        if not identifiers:
            return
        doc_uri = URIRef(identifiers[0])

        #añadimos la clase padre ademas de la subclase
        self.g.add((doc_uri, RDF.type, ZAG.Documento))
        for t in get_tag_list("type"):
            if t in VALID_TYPES:
                self.g.add((doc_uri, RDF.type, ZAG[t]))

        for title in get_tag_list("title"):
            self.g.add((doc_uri, ZAG.titulo, Literal(title, datatype=XSD.string)))

        for desc in get_tag_list("description"):
            self.g.add((doc_uri, ZAG.descripcion, Literal(desc, datatype=XSD.string)))

        for date_str in get_tag_list("date"):
            match = re.search(r"\d{4}", date_str)
            if match:
                self.g.add((doc_uri, ZAG.fecha, Literal(match.group(0), datatype=XSD.gYear)))
                break

        langs = get_tag_list("language")
        if langs:
            self.g.add((doc_uri, ZAG.idioma, Literal(langs[0], datatype=XSD.language)))

        for right in get_tag_list("rights"):
            self.g.add((doc_uri, ZAG.licencia, Literal(right, datatype=XSD.anyURI)))

        for rel in get_tag_list("relation"):
            self.g.add((doc_uri, ZAG.ficheroRelacionado, Literal(rel, datatype=XSD.anyURI)))

        # Entidades enlazadas por URI
        for creator in get_tag_list("creator"):
            p_uri = self._get_or_create(self.personas, creator, "persona", ZAG.Persona, ZAG.nombrePersona)
            self.g.add((doc_uri, ZAG.tieneAutor, p_uri))

        for contrib in get_tag_list("contributor"):
            p_uri = self._get_or_create(self.personas, contrib, "persona", ZAG.Persona, ZAG.nombrePersona)
            self.g.add((doc_uri, ZAG.tieneDirector, p_uri))

        for subj in get_tag_list("subject"):
            m_uri = self._get_or_create(self.materias, subj, "materia", ZAG.Materia, ZAG.nombreMateria)
            self.g.add((doc_uri, ZAG.tieneMateria, m_uri))

        for pub in get_tag_list("publisher"):
            e_uri = self._get_or_create(self.entidades, pub, "entidad", ZAG.EntidadPublicadora, ZAG.nombreEntidad)
            self.g.add((doc_uri, ZAG.publicadoPor, e_uri))

    def save(self, rdf_path):
        os.makedirs(os.path.dirname(rdf_path) or ".", exist_ok=True)
        self.g.serialize(destination=rdf_path, format="turtle")

if __name__ == "__main__":
    rdf_path = "coleccion.ttl"
    docs_folder = "../docs"
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "-rdf":
            rdf_path = sys.argv[i + 1]
            i += 1
        elif sys.argv[i] == "-docs":
            docs_folder = sys.argv[i + 1]
            i += 1
        i += 1

    gen = SemanticGenerator()
    gen.parse_folder(docs_folder)
    gen.save(rdf_path)