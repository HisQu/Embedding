'''
This modul provides classes and their descriptions that are used
within the embedding repository
'''

class Hit:
    def __init__(self, lemma_id: str, score: float):
        self.id_ = lemma_id
        self.score = round(score, 5)

    def __repr__(self) -> str:
        return f'ID = {self.id_}, Score = {self.score}'

class Results:
    def __init__(self, id_: str):
        self.results_list: list[Hit] = []
        self.vector_id = id_

    def add_result(self, new_hit: Hit):
        self.results_list.append(new_hit)

    def update_result(self, new_hit: Hit):
        for hit in self.results_list:
            if new_hit.id_ == hit.id_:
                hit.score = max(new_hit.score, hit.score)

    def sort_self(self):
        self.results_list.sort(key=lambda x: x.score, reverse=True)

    def __repr__(self) -> str:
        self.sort_self()
        if type(self.vector_id) is None:
            return str([hit for hit in self.results_list])
        return f'ID = {self.vector_id},\nHits ={[str(hit) for hit in self.results_list]}'

    def get_result(self) -> list[tuple[str, float]]:
        return [(str(hit.id_), float(hit.score)) for hit in self.results_list]

class QueryInfo:
    def __init__(self, id_: int, pos: int, length: int):
        self.query_id = id_
        self.position = pos
        self.length = length

    def __repr__(self) -> str:
        return f'ID = {self.query_id}, Position = {self.position}, Length = {self.length}'

class Candidate:
    def __init__(self, lemma_id: str, original_score: float, lemma_length: int):
        self.lemma_id = lemma_id
        self.original_score = original_score
        self.weighed_score = original_score * lemma_length

    def update(self, o_score: float, w_score: float):
        self.original_score = o_score
        self.weighed_score = w_score

class CandidatePool:
    def __init__(self):
        self.candidates: list[Candidate] = []

    def add_candidate(self, lemma_id: str, original_score: float, lemma_length: int):
        self.candidates.append(Candidate(lemma_id, original_score, lemma_length))

    def update_candidate_list(self, lemma_id: str, original_score: float, lemma_length: int):
        new_can = Candidate(lemma_id, original_score, lemma_length)
        for can in self.candidates:
            if can.lemma_id == new_can.lemma_id:
                if can.weighed_score < new_can.weighed_score:
                    can.update(new_can.original_score, new_can.weighed_score)

    def sort_pool(self):
        if self.candidates:
            self.candidates.sort(key=lambda x: x.weighed_score, reverse=True)

    def get_hit(self, i: int) -> Hit:
        lemma_id = self.candidates[i].lemma_id
        score = self.candidates[i].original_score
        can = Hit(lemma_id, score)
        return can

    def __repr__(self) -> str:
        return f'<Candidate object> len(candidate_list)= {len(self.candidates)}'