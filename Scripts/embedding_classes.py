'''
Dieses Script enthält die Klassen die für die Verwaltung der Embeddings
genutzt werden
'''
from typing import Optional

class RegestObject:
    '''
    Enthält die ID und den Inhalt eines RG Eintrages. Optional ist
    auch ein Embedding mit übergeben
    '''
    def __init__(self, i: int, header: str, embedding: list[float],
                 lemma: Optional[list[str]] = None):
        self.i = i
        self.header = header
        self.embedding = embedding
        self.lemma = lemma

class SemanticSimilarity:
    '''
    Enthält einen RG Eintrag sowie 
    '''
    def __init__(self, example: RegestObject,
                 hits: list[tuple[int, RegestObject]]):
        self.example = example
        self.hits = hits
