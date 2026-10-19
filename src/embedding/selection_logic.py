'''
This modul provides a selection logic meant for choosing the best hits.
Please consult the tutorial on how to implement your own
selection_logic in case you are interested in that.
'''

from .search_classes import QueryInfo, SimilaritySearchResults, CandidatePool, Hit

def selection_logic(
    input_id: str,
    query_info_list: list[QueryInfo],
    results_per_query: list[SimilaritySearchResults],
    n: int
) -> SimilaritySearchResults:
    '''
    selection_logic() generates a list containing the top n similarity
    hits for a set of queries and their adjacent top hits in a two step
    selection procedure.

    In the first selection level each sublemma, beginning with the longest
    has the chance to contribute its single best hit as long as the list
    does not exceed the specified length. In case multiple sublemmas point
    to the same lemma the higher similarity score is kept.

    In case fewer than n hits were collected in level 1 the remaining slots
    are filled with the top candidates generated in level 2:
    Each candidate is scored based on the sum of len(sublemma) x similarity
    score across all sublemmas that retrieved them. The 2nd level
    prioritizes hits that were called by multiple sublemmas.
    
    Args
        input_id (str): Lemma_Id for which to find similar entries
        query_info_list (list[QueryInfo]): Contains the QueryInfo for each of the Lemma_Ids sublemmas
        results_per_query (list[SimilaritySearchResults]): Contains the found hits for each of the subentries
        n (int): Number of hits to return
    Returns:
        SimilaritySearchResults
    '''
    final_solution = SimilaritySearchResults(input_id)
    seen_lemmas = set()
    # Assigns the lemma id to its position in results_per_query
    result_position = {
        int(res.lemma_id): i for i, res in enumerate(results_per_query)
    }

    # Sorts the sublemmas of the query lemma by their length to prioritize them.
    query_info_list.sort(key=lambda x: x.length, reverse=True)

    # Selection Logic Level 1
    # Each lemma gets to add their own top hit.
    for query_info in query_info_list:
        query_id = query_info.query_id
        query_position = result_position.get(query_id)
        if query_position is None:
            continue

        query_results = results_per_query[query_position].results_list
        if not query_results:
            continue

        # top_hit is the hit with the highest score for the current lemma
        top_hit = query_results[0]
        full_id_str = top_hit.id_
        # used_sublemmmas.add(full_id_str)
        lemma_id_str = full_id_str[:-3]
        sublemma_id_str = full_id_str[-3:].lstrip('0')

        # Skipping Headers
        if sublemma_id_str == "":
            continue

        # If lemma not already in results and <n results added: Add hit to result
        if lemma_id_str not in seen_lemmas:
            if len(final_solution.results_list) < n:
                final_solution.add_result(Hit(lemma_id_str, top_hit.score, sublemma_id_str))
                seen_lemmas.add(lemma_id_str)
        # If lemma already in results: Update the hit in results
        else:
            final_solution.update_result(top_hit)
    # Selection Logic Level 2
    # Generate CandidatePool to fill up final_solution
    if len(final_solution.results_list) < n:
        candidate_pool = CandidatePool()
        seen_candidates = set()
        for query_info in query_info_list:
            query_length = query_info.length
            i = result_position.get(query_info.query_id)
            if i is None:
                continue

            query_results = results_per_query[i].results_list
            if not query_results:
                continue

            # Looking at each hit for each query_info
            for hit in query_results:
                full_id_str = hit.id_
                lemma_id_str = full_id_str[:-3]
                sublemma_id_str = full_id_str[-3:].lstrip('0')

                # Skipping headers
                if sublemma_id_str == "":
                    continue

                # If lemma ID already in results: Update hit in results
                if lemma_id_str in seen_lemmas:
                    final_solution.update_lemma(Hit(lemma_id_str, hit.score, sublemma_id_str))

                # If lemma ID not in seen_candidates: Add to candidate_pool
                elif lemma_id_str not in seen_candidates:
                    candidate_pool.add_candidate(lemma_id_str, hit.score, query_length, sublemma_id_str)
                    seen_candidates.add(lemma_id_str)
                # if lemma ID in seen_candidates: Update candidate_pool
                else:
                    candidate_pool.update_candidate_list(lemma_id_str, hit.score, str(query_info.query_id))

        candidate_pool.sort_pool()
        # Add candidates from candidate_pool to final_solution while less than n results found
        for i in range(0, len(candidate_pool.candidates)):
            if len(final_solution.results_list) == n:
                break
            hit = candidate_pool.get_hit(i)
            final_solution.add_result(hit.id_, hit.score)
    return final_solution
