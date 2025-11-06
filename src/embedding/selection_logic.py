'''
This modul provides a selection logic meant for choosing the best hits.
Please consult the tutorial on how to implement your own implementing
selection_logic in case you are interested in that.
'''

from .search_classes import QueryInfo, Results, CandidatePool

def selection_logic(
    input_id: str,
    query_info_list: list[QueryInfo],
    results_per_query: list[Results],
    n: int
) -> Results:

    final_solution = Results(input_id)
    seen_lemmas = set()
    used_sublemmmas = set()
    result_position = {int(res.vector_id): i for i, res in enumerate(results_per_query)}

    query_info_list.sort(key=lambda x: x.length, reverse=True)

    for query_info in query_info_list:
        pos = query_info.query_id
        if not result_position[pos]:
            continue

        top_hit = results_per_query[result_position[pos]].results_list[0]
        full_id_str = top_hit.id_
        used_sublemmmas.add(full_id_str)
        lemma_id_str = full_id_str[:-3]
        sublemma_id_str = full_id_str[-3:].lstrip('0')
        if sublemma_id_str == "":
            continue

        if lemma_id_str not in seen_lemmas:
            if len(final_solution.results_list) < n:
                final_solution.add_result(top_hit)
                seen_lemmas.add(lemma_id_str)
        else:
            final_solution.update_result(top_hit)

    if len(final_solution.results_list) < n:
        candidate_pool = CandidatePool()
        candidates = set()
        for query_info in query_info_list:
            query_length = query_info.length
            i = result_position[query_info.query_id]
            for hit in results_per_query[i].results_list:
                full_id_str = hit.id_
                lemma_id_str = full_id_str[:-3]
                sublemma_id_str = full_id_str[-3:].lstrip('0')
                if sublemma_id_str == "":
                    continue
                if lemma_id_str in seen_lemmas:
                    final_solution.update_result(hit)
                elif lemma_id_str not in candidates:
                    candidate_pool.add_candidate(lemma_id_str, hit.score, query_length)
                    candidates.add(lemma_id_str)
                else:
                    candidate_pool.update_candidate_list(lemma_id_str, hit.score, query_length)

        for i in range(0, len(candidate_pool.candidates)):
            if len(final_solution.results_list) < n:
                break
            hit = candidate_pool.get_hit(i)
            final_solution.add_result(hit)
    return final_solution
