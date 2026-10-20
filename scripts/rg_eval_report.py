# Evaluation tooling only; excluded from the installed embedding package.
"""Assemble the research report from frozen pilot artifacts, without a model judge."""

import argparse
import html
import json
from pathlib import Path

import numpy as np

MODELS = ["production", "bge-m3", "e5-instruct", "qwen-0.6b"]
NAMES = {
    "production": "Production multilingual MPNet",
    "bge-m3": "BGE-M3",
    "e5-instruct": "E5-large-instruct",
    "qwen-0.6b": "Qwen3-Embedding-0.6B",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    if value["mean"] is None:
        return "not estimable"
    a, b = value["ci95"]
    return f"{100 * value['mean']:.1f}% [{100 * a:.1f}, {100 * b:.1f}]"


def number(value):
    a, b = value["ci95"]
    return f"{value['mean']:.3f} [{a:.3f}, {b:.3f}]"


def build(output, report):
    rows = read(output / "data/sample.json")
    stats = read(output / "data/corpus-stats.json")
    analysis = read(output / "analysis.json")
    metrics = {m: read(output / f"runs/{m}/metrics.json") for m in MODELS}
    expert = {m: read(output / f"expert/{m}.json") for m in MODELS}
    dataset = read(output / "expert/dataset.json")
    lexical = read(output / "runs/char-tfidf/metrics.json")
    sections = []
    sections.append("""# RG embedding evaluation: phase 1

Date: 2026-10-20. Local experiment on Kraris-GPTler. No production change, commit, push, paid API, API key, or full-corpus encoding. Historical public RG text only.

## Verdict

Do not adopt a new default from this pilot alone. The production encoder retrieves related formulae, but its index is not validated for all proposed v2 uses. Its 128-token limit, preprocessing errors, and unnormalised averaging are material weaknesses. E5-instruct and BGE-M3 merit full-corpus comparison. Qwen0.6B provides an architecture control but has a CPU latency cost. Keep lexical retrieval: it wins several literal anchor checks. Treat similarity as candidate generation, never proof of entity or record equivalence.

The strongest task-specific evidence is the team's ten expert-annotated subentries. They link entries to ontology labels, not to similar entries. Their results below therefore take precedence for **entry-to-term retrieval**, but cannot settle **few-shot entry selection**. The blinded human sheet remains blank.

## What would count as working?

| Use | Necessary evidence | What this pilot cannot establish |
|---|---|---|
| Few-shot examples | Better annotation quality with a fixed model, prompt, ontology and eligible accepted examples; diverse, correctly annotated examples | Similar names, diocese or wording do not establish useful annotation transfer. No accepted annotation pool or downstream NER experiment was used. |
| Expert search | Domain-reviewed relevance for Latin, German and cross-language questions; lexical and semantic baselines; long-text coverage | Corpus neighbours are not representative user questions. Five German probes have no expert relevance labels. |
| Equivalence | High precision on domain-confirmed same/different persons, benefices, terms and assertions, including hard negatives | An identical name can denote different people. Shared formulae do not imply equivalent assertions. No universal score threshold follows. |
| Subsets | Eligibility applied before top-k, exact reference rankings, correct self-exclusion; relevance evaluated within representative scopes | Post-filtering a global top-five can return too few results. Small-scope success does not establish corpus-wide relevance. |

## Expert controls: strongest available labelled signal

The source is read only through Git objects from `legacy/deps/Ontology-Development`, not by switching its checkout. The workbook has one sheet, six columns and ten data rows. The YAML is the text export of that workbook. It contains `entry_id`, `subentry_id`, `Header`, `Sublemma`, `Ontologie Klassen` and expert notes. Repeated labels within a row are deduplicated for retrieval: the resulting 142 positive entry-label relationships cover 61 distinct strings.

The examples are RG 1/1, 2/1, 3/1421, 4/1, 5/1, 6/20, 7/1077, 8/172, 9/145 and 9/5650. Every subentry ID is 1. Four entries are the first record of their volume; none is from RG 10. This is a selected demonstration/control set, not a random benchmark. Its notes explicitly say that sex, marital status and ecclesiastical status are often inferred without corresponding strings. The accompanying manual annotation document demonstrates RG V/1 with implicit roles and classifications.

Git history dates the workbook addition to 2026-01-26 (`9d1db23`, contributor handle `markur4`). This identifies the committer, **not proof of who annotated or adjudicated each row**. The inspected files provide no row-level annotator identities, selection protocol, inter-annotator agreement, or exhaustive-negative protocol. The YAML export was added on 2026-02-26 (`38169ed`). The 2026-04-17 rename (`cbdfc01`) explicitly says no file content changed. The converter and workflow document Excel as the edited source and YAML as a generated review export. The inspected v1 `embed_eval.py` does not consume this resource: it uses random IDs and average similarity instead.
""")
    sections.append(f"""Frozen control source: `{dataset["source_revision"]}`. For the wider candidate vocabulary, use the ontology at the workbook's original commit `{dataset["ontology_revision"]}` rather than silently pairing old controls with today's renamed ontology. That ontology supplies {dataset["ontology_class_labels"]} distinct class-label strings. Add the five expert target strings absent from its class-label set: {", ".join("`" + s + "`" for s in dataset["missing_positive_labels"])}. Collapse only mechanically identical underscore/space spellings. This produces **{len(dataset["candidate_labels"])} candidate labels**. No synonym guessing, definitions, RG trigger strings or example passages enter the candidate texts.

The derived task is **header plus the annotated subentry → German ontology label**. Candidate text is its label with underscores replaced by spaces. Instruction encoders receive a fixed task-specific instruction, separate from the few-shot instruction. This is a deliberately plain label-only test, not the richer term-card representation v2 may eventually use. It avoids examples leaking answers, but may understate models that need definitions. Some expert targets are inferred types or source categories, so nearest-neighbour retrieval alone is not a complete annotation system.

Recall@k is the fraction of that entry's known labels in the first k results, macro-averaged across ten entries. MRR is reciprocal rank of the **first** known relevant label; it does not measure recovery of every required class. Intervals are percentile bootstrap intervals with 1,000 resamples of the ten entries, not of the 142 correlated pairs. With only ten selected entries these intervals are unstable and do not establish generalisation across RG.

### Wider historical ontology vocabulary: primary expert result

| Encoder / text | Recall@5, 95% interval | Recall@10, 95% interval | Recall@20, 95% interval | MRR, 95% interval |
|---|---:|---:|---:|---:|
""")
    for m in MODELS:
        for v in ["raw", "expanded"]:
            e = expert[m][f"ontology_{v}"]
            sections.append(
                f"| {NAMES[m]} / {v} | {percent(e['recall5'])} | {percent(e['recall10'])} | {percent(e['recall20'])} | {number(e['mrr'])} |\n"
            )
    sections.append("""
### Restricted 61-label vocabulary: sensitivity check

This vocabulary includes only labels used as positives somewhere in the controls. It is easier and selection-biased. Under a random ranking its expected Recall@10 is 10/61 = 16.4%, compared with about 1.4% in the wider vocabulary. This distinction matters more than a model's average cosine score.

| Encoder / expanded text | Recall@5 | Recall@10 | Recall@20 | MRR |
|---|---:|---:|---:|---:|
""")
    for m in MODELS:
        e = expert[m]["closed61_expanded"]
        sections.append(
            f"| {NAMES[m]} | {percent(e['recall5'])} | {percent(e['recall10'])} | {percent(e['recall20'])} | {number(e['mrr'])} |\n"
        )
    sections.append("""
The detailed expert artifacts retain every entry's positive ranks, top ten and Recall@1/5/10/20. Do not treat MRR near one as successful ontology coverage: retrieving a broad label early while missing most specific labels is possible. Unlabelled additional relevant classes are not established negatives. This resource is stronger than string proxies for its intended annotation associations, but does not supply an entry-to-entry gold set or an equivalence benchmark.

For example, expanded RG 1/1 mentions carrying papal letters. Production ranks `Papst` first and `Päpstliche_Littera` ninth, yet puts `Person` at 654 and several implicit status labels near the bottom. E5 puts `Papst` and `Päpstliche_Littera` first and second, but still misses most required labels. BGE's first expert-positive is at rank 21 for this query despite its better average across entries. Neither a plausible neighbour nor MRR alone establishes annotation coverage. BGE's restricted-vocabulary Recall@10 is about 28%, but its wider-vocabulary result is about 6%; vocabulary design materially changes the apparent result.

## Corpus and sample
""")
    sections.append(f"""The ten JSON exports contain {stats["entries"]:,} records and {stats["subentry_count"]:,} nonempty subentries. There are {stats["repeated_normalized_header_groups"]} repeated normalized-header groups, {stats["crossvolume_repeated_header_groups"]} spanning volumes. Example: `Albertus dux Austrie` occurs in RG 1, 2, 3, 4 and 6. These are candidate links, not verified person identity. The crude editorial marker detector finds {stats["editorial_reference_marker_count"]} records with `siehe`, `vgl` or directional `s. o./u.` markers. It misses Latin `v.` references and does not resolve targets. No cross-reference accuracy claim is made.

The exports contain 5,701 header-only records, 5,610 in RG 10, and 568 nonnumeric keys including appendix forms. These are source-format facts, not proof that the deployed MongoDB index omitted them: server preprocessing and the server index were unavailable. The historical Python loop requires subentries and integer vector IDs, so import mapping and coverage need verification. The sample includes {analysis["preprocessing"]["sample_header_only"]} header-only records and {analysis["preprocessing"]["sample_non_numeric_ids"]} nonnumeric keys. Whole-record experiments keep them; historical aggregation diagnostics exclude header-only records.

Seed 20261020 selects **5,000 records**: 500 per volume, with 100 sampled from each of five within-volume character-length bands. All models see the same ordered sample. This deliberately overweights smaller volumes and gives coverage of length bands; aggregate results are unweighted sample statistics, not population estimates. Exact source hashes and the sample are retained locally. Expert controls remain separate and are not forced into this random sample.

## Model-independent structural signals

Three raw-text anchors define weak positives: an exact normalized petitioner-prefix string of at least three words; a token preceding `dioc`; and an exact short phrase following `eccl.`. No embedding model supplies labels. These detectors are intentionally conservative in spelling but not in historical identity. They miss variants and may conflate people, churches, saints and formulae. The church detector is **not a verified benefice linker**. A shared diocese is especially broad. Precision should not be inferred from these hit rates.

Hit@5 asks whether at least one known anchor-positive appears in the top five, excluding the query. Queries without another anchor-positive are excluded. Only ten queries have repeated name anchors (eight have a cross-volume positive), versus 3,914 for diocese and 1,360 for church phrases. The name signal is too small for a meaningful model ranking. Bootstrap intervals below resample queries; shared labels and records make them optimistic. A future cluster bootstrap should resample linked entities or query families. Results are **proxies**, not gold relevance or downstream NER accuracy.

| Retrieval method | Name anchor Hit@5 | Diocese anchor Hit@5 | Church phrase Hit@5 |
|---|---:|---:|---:|
""")
    for m in MODELS:
        sections.append(
            f"| {NAMES[m]} | "
            + " | ".join(
                percent(metrics[m][k]["hit5"])
                for k in ["name_anchor", "diocese_anchor", "church_anchor"]
            )
            + " |\n"
        )
    sections.append(
        "| Character TF-IDF | "
        + " | ".join(
            percent(lexical[k]["hit5"])
            for k in ["name_anchor", "diocese_anchor", "church_anchor"]
        )
        + " |\n"
    )
    sections.append(
        "| Random five | "
        + " | ".join(
            percent(analysis["random_hit5"][k])
            for k in ["name_anchor", "diocese_anchor", "church_anchor"]
        )
        + " |\n"
    )
    sections.append("""
Character TF-IDF uses word-boundary character 3–5 grams, min_df=2 and at most 100,000 features, with exact cosine ranking. It is a lexical control, not BM25 or v2's final full-text search. It has an expected advantage on exact string-defined positives. Its strong performance is evidence that a dense-only expert search would discard useful literal signals, not proof it understands Latin better.

## Production setup: three separate issues

### Abbreviation expansion can change meaning

The unchanged packaged table has identity `rg-abbreviations/1`, SHA-256 `c9dbf88f92ee47729982ffeeee8ecfb8ca5bfc4fd4efc4448b0090f404ea6737`. The package's expansion implementation is reused, not rewritten. The table contains `et.` → `etas`; the algorithm removes full stops before matching. Consequently the raw conjunction in `can. et preb.` becomes `can. etas preb.`. This is visible in RG `10602766`, not merely in a synthetic test. It also resolves `Cur.` in a diocesan context to `curia ohne Zusatz: Romana curia`, and inserts explanations such as `(Plural)` and `(als Ablativus absolutus)`. These are problematic inputs to a semantic encoder. Compatibility with v1 is not evidence of philological correctness.
""")
    p = analysis["preprocessing"]
    sections.append(f"""In this sample {p["raw_records_with_et"]} raw records contain the word `et`; {p["expanded_records_with_etas"]} expanded records contain `etas`, and {p["expanded_records_with_editorial_gloss"]} contain one of the inspected editorial gloss markers. These counts do not attribute every `etas` to one rule or prove every expansion wrong. They establish that the issue is not isolated.

For whole-record production-model indexes, expansion minus raw Hit@5 is {percent(analysis["expanded_minus_raw_diocese_anchor_hit5"])} for dioceses and {percent(analysis["expanded_minus_raw_church_anchor_hit5"])} for church strings (paired bootstrap; units are percentage points). Mean top-five set overlap between raw and expanded indexes is {percent(analysis["expansion_top5_overlap"])}. The exact-anchor test rewards raw spellings, so these differences alone cannot prove semantic harm. Read them together with the concrete corruption and expert raw/expanded results. Keep the legacy table frozen for reproduction; propose a separately versioned correction and re-review it before making a new production index.

### Truncation is real

| Encoder | Saved maximum | Pilot cap | Expanded whole records exceeding cap / 5,000 | Median / 99th-percentile token length |
|---|---:|---:|---:|---:|
""")
    for m in MODELS:
        r = metrics[m]["run"]
        l = r["lengths"]["expanded"]
        sections.append(
            f"| {NAMES[m]} | {r['native_max']:,} | {r['effective_max']:,} | {l['over_cap']:,} ({l['over_cap'] / 50:.2f}%) | {l['quantiles'][0]:.0f} / {l['quantiles'][3]:.0f} |\n"
        )
    legacy = metrics["production"]["legacy_aggregation"]
    sections.append(f"""
The historical representation is different: normalize each header-plus-subentry vector, then average them for retrieval. On {legacy["valid_records"]:,} sampled records with subentries, **{legacy["units_over_native"]:,}/{legacy["subentry_units"]:,} header-plus-subentry units ({100 * legacy["units_over_native"] / legacy["subentry_units"]:.1f}%) exceed 128 tokens**. Its 99th-percentile length is {legacy["subentry_token_quantiles"][3]:.0f} tokens. Head-only text also exceeds 128 tokens in {metrics["production"]["run"]["lengths"]["expanded_header"]["over_cap"]} sampled records. Long records cannot be rescued just by choosing the head. The current component's newer generic transformer flow uses a 512-token cap; it is not automatically the historical sentence-transformers pipeline. Do not conflate the two.

The BGE and Qwen pilot caps intentionally stop at 1,024, below their advertised maxima. Their full-context quality has not been measured. Prompt tokens consume part of instruction models' windows; the text-only over-cap counts are therefore lower bounds for their prompted queries. Compare native configurations for deployment and a common cap as a separate model-only ablation in phase 2. Do not attribute every model gain to training when context coverage also changed.

### Averages and scores

`legacy/pipelines/NER/src/ner/scripts/example_retrieval.py` constructs a temporary eligible-example FAISS `IndexFlatIP`, averages each entry's normalized subentry vectors, and does not normalize the averages. Its scores are inner products of means, not cosine between those means. Candidate norm can affect ranking; the query norm alone cannot change a fixed query's ordering.

On the valid-subentry sample, normalizing the mean changes the top hit for **{100 * legacy["normalizing_changes_top1_fraction"]:.1f}%** of queries. This is ranking sensitivity, not proof that the corrected ranking improves annotation. Keep both variants in phase 2. Server index weights/revisions were unavailable, so this is a local reconstruction of the inspected historical code, not bitwise validation against deployed vectors.

## Diagnostics, robustness and subsets

All main pilot vectors are L2-normalized in float32 after GPU fp16 encoding, and ranked by exact CPU FAISS inner product. Self-hits are removed. Asymmetric models use a fixed English retrieval instruction only for queries; documents have no instruction. No learned reranker or LLM judge participates.

| Encoder | Median top-one score | Median random score | Mean top-one minus random | Top 1% of records' share of top-five hits | Maximum appearances |
|---|---:|---:|---:|---:|---:|
""")
    for m in MODELS:
        d = metrics[m]["diagnostics"]
        sections.append(
            f"| {NAMES[m]} | {d['top1_quantiles'][2]:.3f} | {d['random_quantiles'][2]:.3f} | {d['top1_minus_random']['mean']:.3f} | {100 * d['top1_percent_hub_share']:.2f}% | {d['max_top5_occurrences']} |\n"
        )
    sections.append("""
Random pairs already receive appreciable scores. The distributions overlap, and scores are model-specific ranking quantities, not probabilities. The largest raw cosine is not the best model. Hubness may reflect genuine recurring formulae or embedding collapse; neither its presence nor its reduction proves relevance. The artifacts retain score quantiles, top-one/top-two gaps and named hub records for inspection. No equivalence cutoff is calibrated without verified positive and hard-negative pairs.

Robustness probes use the same fixed 200 queries against each model's expanded index. Top-five overlap with the full-expanded-query ranking is shown below. Raw queries deliberately mismatch expanded documents; the production raw-index ablation above is the matched comparison. Reidentifying the query itself is logged separately and is not counted as retrieval relevance.

| Encoder | Raw query overlap | Header-only overlap | Last-subentry-only overlap |
|---|---:|---:|---:|
""")
    for m in MODELS:
        sections.append(
            f"| {NAMES[m]} | "
            + " | ".join(
                percent(metrics[m]["robustness"][k]["top5_overlap"])
                for k in ["raw", "expanded_header", "last_subentry"]
            )
            + " |\n"
        )
    sections.append("""
The five additional German task probes concern a Mainz benefice, illegitimate birth dispensation, a Benedictine monastery, a parish-church dispute and a marriage dispensation. Their top-five texts are retained in each metrics artifact and included in the blinded sheet. They are hand-written probes without known relevance sets; no German recall figure is manufactured. The raw German-marker detector is contaminated by proper names and expansion inserts German glosses, so it cannot provide a defensible language-stratified accuracy estimate. Phase 2 needs historian-authored German questions and equivalent Latin questions.

For 200 queries, an eligible scope is the next RG volume (500 candidates). Searching that scope produces exactly five eligible hits. Searching globally and then filtering its top five retains on average:
""")
    sections.append(
        ", ".join(
            f"{NAMES[m]} {analysis[m]['global_top5_then_volume_filter_mean_count']:.2f}/5"
            for m in MODELS
        )
        + ". This is a correctness diagnostic for scope handling, not model relevance. Use eligibility before top-k, as the historical annotated-example mini-index does.\n"
    )
    sections.append("""
## Five concrete searches

These five queries are purposive diagnostics, not a new gold set. Scores are comparable within each ranking only. Text is expanded using the unchanged table, including its known errors. Snippets below show at most 190 characters; the complete texts and ranks remain in local artifacts. The following comments are a limited research sanity check, **not Johannes's blinded ratings**.
""")
    comments = {
        2722: "Name collision and curia formulae: production confuses Johannes de Curia with Johannes in Curia and other curial clerics. Qwen surfaces the short same-name reference 10101861, but a name match does not establish identity. BGE/E5 mostly return Cologne provision or litigation formulae, which might aid annotation without being the same person.",
        520: "A German place-name fragment introduces a chapel of St Leonard in Passau diocese with an indulgence. BGE's Achleitten chapel of St Leonard is an especially plausible annotation analogue. Production's first hit is a cleric with an expectative benefice, showing that diocese agreement alone can hide a task mismatch. E5 and Qwen find chapel/indulgence material mixed with weaker matches.",
        2487: "This is the longest sampled record, about 7,273 XLM-R tokens after expansion. Production's hits strongly repeat Jacobus/Traiectum from the beginning. Longer-cap models find broader benefice/provision material, but none sees the full text at the pilot cap. A plausible head match cannot establish coverage of later requests or events.",
        4200: "The query concerns litigation over a canonry/prebend. Hits often preserve Würzburg diocese or provisioning formulae while changing the litigants, office and transaction. Several look useful as annotation examples; none should be treated as an equivalent assertion from the displayed snippet.",
        2978: "The cross-volume Baldewinus de Randen match 10900378 is visible across models, at different ranks. Matching name, diocese and academic status makes it a strong human-review candidate. Other hits share benefice and place formulae. This is still not an automatically established same-person link.",
    }
    for i in [2722, 520, 2487, 4200, 2978]:
        r = rows[i]
        sections.append(
            f"\n### Query `{r['id']}`\n\n> {r['expanded'][:500]}\n\n{comments[i]}\n\n"
        )
        sections.append(
            "| Model | Rank | Hit ID | Score | Expanded snippet |\n|---|---:|---|---:|---|\n"
        )
        for m in MODELS:
            hits = np.load(output / f"runs/{m}/neighbours.npz")
            for rank, (j, s) in enumerate(
                zip(hits["indices"][i, :5], hits["scores"][i, :5]), 1
            ):
                snippet = (
                    rows[j]["expanded"][:190]
                    .replace("|", "/")
                    .replace("\n", " ")
                    .replace("\r", " ")
                )
                sections.append(
                    f"| {NAMES[m]} | {rank} | `{rows[j]['id']}` | {s:.4f} | {snippet}… |\n"
                )
    sections.append("""
## Candidate audit

January candidates are the baseline inventory, not all encoded in this bounded pilot. `thenlper/gte-large` is the English GTE model, not a newer multilingual GTE. The Latin fine-tune is not assumed to have a valid derivative licence or proven RG quality. The two sentence-transformers MPNet models are distinct: v1 production is **paraphrase-multilingual-mpnet-base-v2**; v2's V-4 draft names **all-mpnet-base-v2**. Existing vectors cannot be called interchangeable across that difference.

The following model-card audit was checked on 2026-10-20. Parameter/weight estimates, token limits, pooling contracts and licences come from linked primary cards/configurations. Leaderboard numbers are deliberately not used as RG quality evidence. No API-only model is a candidate. CPU figures below are local measurements only for the four pilot models; all other CPU values are unknown, not inferred from GPU leaderboards.
""")
    audit = (output / "research/model-candidates.md").read_text(encoding="utf-8")
    start = audit.index("**Memory arithmetic")
    end = audit.index("## Which Latin-specific")
    audited = []
    for line in audit[start:end].splitlines(keepends=True):
        if line.startswith("|"):
            cells = line.rstrip().split("|")[1:-1]
            if "Exact public model" in cells[0]:
                cpu = " CPU seconds/query (local median) "
            elif cells[0].strip().startswith("---"):
                cpu = "---:"
            else:
                match = next(
                    (
                        m
                        for m in MODELS
                        if "[" + metrics[m]["run"]["model"] + "]" in cells[0]
                    ),
                    None,
                )
                cpu = (
                    f" {metrics[match]['run']['cpu_median_seconds']:.3f} measured "
                    if match
                    else " unmeasured "
                )
            cells.insert(-1, cpu)
            line = "|" + "|".join(cells) + "|\n"
        audited.append(line)
    sections.append("".join(audited))
    sections.append("""
SPhilBERTa is a sentence encoder, but original Latin-BERT and base LaBERTa are token/masked-language models, not drop-in sentence retrievers. The ITSERR Bible-domain models are contrastive retrievers with custom loading and undeclared derivative licences; German transfer and RG quality remain unverified. The Latin-named silencesys card reports denoising-autoencoder training and no retrieval evaluator, so its name is not evidence of better RG retrieval. Keep only clearly licensed sentence encoders in a public deployment shortlist. Consult the retained audit for the full Latin-specific discussion.

### Measured CPU query latency and memory

Warm, single-query encoding on this PC, eight torch threads, fp32, 20 fixed queries spread across the 5,000 sample records, with each model's declared pilot cap. GPU memory is released before CPU timing. This is **not the server's latency**, excludes model load and index search, and mixes lengths. The small p95 is noisy; other programs were not stopped. CPU weight memory can be roughly double fp16 weights and load/conversion peaks can be higher.

| Encoder | Median seconds | p95 seconds | Peak GPU allocation (GiB) | GPU-stage elapsed seconds |
|---|---:|---:|---:|---:|
""")
    for m in MODELS:
        r = metrics[m]["run"]
        sections.append(
            f"| {NAMES[m]} | {r['cpu_median_seconds']:.3f} | {r['cpu_p95_seconds']:.3f} | {r['peak_allocated_gib']:.2f} | {r['gpu_seconds']:.1f} |\n"
        )
    sections.append("""
Peak allocation is the torch process allocation, not total board usage; other programs used about 3 GiB at the start. The process limit was 78% of the 24 GiB card, with conservative batches. GPU-stage elapsed includes some CPU ranking/bootstrap work, so it is not pure kernel time. Exploratory diagnostic reruns were followed by a serial final pass; only that pass supplies reported latency/timing. No full corpus was encoded. Model processes exit between runs; no other application's process was stopped.

## Human review and optional judge

Open [the blinded sheet](../../../.local/embedding-eval/review/human-review.html). It contains 20 queries: 15 sampled original-entry queries across all ten volumes and five German task probes. Each pool is the deduplicated union of each of the four encoders' top five. Model names, ranks and scores are hidden, and candidates are shuffled. IDs remain visible for historical checking. Four independent ratings are blank: useful annotation example, same topic/relation, same entity/institution, equivalent record/assertion. A reason field catches misleading formulae and expansion errors. Do not inspect `blind-key.json` until ratings are frozen. Export the ratings JSON; local browser storage is not a backup.

This is a small convenience/stress sample, not a population study. Query and candidate selection is biased by the tested models, so add judged lexical-only hits and hard negatives before a final comparison. Score MRR/nDCG/precision on the pooled ratings and bootstrap by query. Keep useful-example judgements distinct from identity. The sheet is prepared but **not filled by the agent**.

No LLM judge was run. If added later, use a public local judge from a different family than the embeddings it judges, keep the same blinded rubric, and freeze human labels before examining judge output. Report weighted agreement and disagreement cases against human ratings on the same query-candidate pairs, plus a prevalence-aware statistic such as weighted Cohen's kappa. Judge output is a weak extra signal and cannot replace expert annotation. Agreement is currently not measurable.

## Proposed phase 2: bounded by two GPU hours

Run five primary models: production multilingual MPNet (control), E5-large-instruct (retrieval candidate), BGE-M3 (longer-context and no instruction asymmetry), Granite 97M multilingual R2 (CPU-focused reserve), and SPhilBERTa (clearly licensed Latin sentence-encoder diagnostic). Add Qwen0.6B as a sixth only if its blinded semantic gains justify its measured CPU cost. This is a proposed experiment, not a switch decision. Do not add Qwen4B/8B to a CPU-query deployment without a separate latency justification.

Freeze corpus version and candidate scopes. Complete the expert-pair recall/MRR test for new models with the same historical ontology vocabulary, then ask historians to expand it with RG 10, later subentries, rare labels, hard negatives and held-out entries. Add actual entity-confirmed cross-volume pairs and resolve explicit references; the current string anchors are insufficient. Detect near-duplicates lexically, adjudicate them, and test model recall without allowing near-duplicate leakage across evaluation splits.

Compare raw, unchanged expanded and an expert-approved corrected expansion version. For production, compare the historical unnormalised mean with normalized means. For all models, compare common-cap and native-cap results; evaluate subentry/chunk aggregation and token-weighted alternatives for long records, avoiding blind concatenation. Evaluate a frozen eligible annotated pool for few-shot selection and measure downstream annotation accuracy with fixed prompts, rather than cosine alone. Add BM25/character matching and reciprocal-rank hybrid search. Validate subset search before top-k across small, large and sparse eligible scopes.

A conservative planning budget is 10 GPU minutes for production variants, 20 each for BGE/E5, 10 for Granite, 10 for SPhilBERTa, and up to 20 for optional Qwen: 90 minutes, leaving 30 minutes for chunking and diagnostic reruns. This is a cap and rough estimate, not a benchmark guarantee. The 5,000-record timings suggest basic whole-record passes fit comfortably, but full-context/chunk runs grow with token count, not record count. Stop at two GPU hours and record any incomplete arm. Model downloads, corpus preprocessing, CPU benchmarking and Johannes's review take additional wall time. No phase-2 job is started here.

Before accepting a switch, the human sheet should settle whether modern encoders improve actual annotation analogues or merely topic matches, whether raw/corrected text beats the legacy expansions, whether German search works, and whether same-name/diocese distractors remain dangerous. A full-corpus ranking may differ from the 5,000-document search space. Acceptance also needs server-CPU measurements with fixed thread count, cold/warm latency, memory, and a declared latency target.

## Reproduction and retained artifacts

Evaluation scripts live on local branch `eval/rg-retrieval`, based on Embedding `dev` at `581d76294180452bab7be72ddaf920168abc6746`. They reuse package expansion and FAISS/SentenceTransformer contracts; v1's average-own-score evaluator was inspected but not reused as a quality metric. Legacy files remain unchanged. Unrelated v2 edits were left alone.

Commands, run from the DMW root (use the retained `.local/embedding-eval/.venv/Scripts/python.exe`):

```powershell
python components/Embedding/scripts/rg_eval_data.py --corpus legacy/corpus/RG_data/rg_json --output .local/embedding-eval/data
python components/Embedding/scripts/rg_eval_pilot.py --output .local/embedding-eval --model production --revision <recorded SHA>
# Repeat serially for bge-m3, e5-instruct, qwen-0.6b with their recorded SHAs.
python components/Embedding/scripts/rg_eval_pilot.py --output .local/embedding-eval --model char-tfidf
python components/Embedding/scripts/rg_eval_expert.py --output .local/embedding-eval --repo legacy/deps/Ontology-Development
python components/Embedding/scripts/rg_eval_expert.py --output .local/embedding-eval --model production
# Repeat the expert command serially for the other three models.
python components/Embedding/scripts/rg_eval_analysis.py --output .local/embedding-eval
python components/Embedding/scripts/rg_eval_review.py --output .local/embedding-eval
```

`rg_eval_data --output` names the data directory, whereas other scripts' `--output` names the run root. Never run encoders concurrently. Hub downloads are unauthenticated, pinned, and stored under the run root's `hf` directory. `trust_remote_code=False`. The frozen controls are read through `git show`; no legacy branch checkout occurs.

| Model | Recorded Hub revision |
|---|---|
""")
    for m in MODELS:
        sections.append(
            f"| {metrics[m]['run']['model']} | `{metrics[m]['run']['revision']}` |\n"
        )
    run = metrics["production"]["run"]
    sections.append(
        "\nEnvironment: "
        + ", ".join(f"{k} `{v}`" for k, v in run["versions"].items())
        + f"; CUDA runtime `{run['cuda']}`, NVIDIA driver `610.88`, RTX 4090 24 GiB, Windows 11, Python 3.12.10. CPU: AMD Ryzen 7 7800X3D. Pin package versions from `environment-freeze.txt`; numerical ties and fp16 rounding can vary across kernels.\n"
    )
    sections.append("""
Retained under `.local/embedding-eval/`: exact sample and source statistics; downloaded model snapshots; float32 corpus/query vectors and top-ten neighbours; metrics with complete CPU samples; expert source/ontology snapshots and per-label ranks; raw-versus-expanded and aggregation diagnostics; the review HTML and separate key; model-card/config snapshots with source manifest; logs and package freeze. No container or Docker resource was created. These support the planned phase-2 reuse; they are outside the component/v2 tracked source trees.

Space accounting and verification are recorded in `completion.json` in that directory and appended below after final checks. The pilot report does not claim a calibrated equivalence threshold, validated NER improvement, or deployment-ready replacement.
""")
    if (output / "completion.json").exists():
        completion = read(output / "completion.json")
        sizes = completion["directories_logical_bytes"]
        sections.append(
            f"""\n### Final verification and space\n\nArtifact checks passed: exact sample strata and unique IDs; workbook/YAML equality; finite unit vectors; independent exact-ranking comparisons against FAISS; expert recall/MRR arithmetic; and all 354 blinded candidates unreviewed. Ruff check and formatting pass for the seven evaluation scripts.\n\nRetained logical size is {completion["total_logical_bytes"] / 2**30:.2f} GiB: model snapshots {sizes["hf"] / 2**30:.2f} GiB, the reusable CUDA environment {sizes[".venv"] / 2**30:.2f} GiB, vectors/rankings {sizes["runs"] / 2**20:.1f} MiB, and other data/research/review files. These are logical file sizes, not unique physical allocation; package caches may use hardlinks.\n\nRecorded encoding/diagnostic-stage elapsed time across successful retained logs, including exploratory reruns, is {completion["gpu_stage_elapsed_seconds_including_repeats"] / 60:.1f} minutes. These timers include some CPU diagnostics and exclude checkpoint loading/downloads and CPU latency measurement; they are not pure GPU kernel time. The run remained within the 45-GPU-minute pilot allowance. Only final serial passes supply the reported results.\n\nAutomatic approval review rejected deletion of the verified disposable `uv-cache` path, with reason “blocked by policy.” It remains at {sizes["uv-cache"] / 2**20:.1f} MiB. No alternate deletion was attempted. **Reclaimed space: 0 bytes.** No owned container remains; none was created. Full-corpus phase 2 was not started.\n"""
        )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("".join(sections), encoding="utf-8")
    # Concise inline result, separate from the lengthy research report.
    cells = "".join(
        f"<tr><td>{html.escape(NAMES[m])}</td><td>{expert[m]['ontology_expanded']['recall10']['mean']:.1%}</td><td>{expert[m]['ontology_expanded']['mrr']['mean']:.3f}</td><td>{metrics[m]['run']['cpu_median_seconds']:.2f}s</td></tr>"
        for m in MODELS
    )
    summary = (
        '<!doctype html><html><meta charset="utf-8"><style>body{font:15px var(--font-sans,system-ui);color:var(--foreground)}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:12px 8px;border-bottom:1px solid var(--border,#ccc)}small{color:var(--muted-foreground,#666)}p{line-height:1.5}</style><p><b>Expert controls: ten annotated subentries → ontology labels</b></p><table><tr><th>Encoder</th><th>Recall@10</th><th>MRR</th><th>Local CPU median</th></tr>'
        + cells
        + "</table><p><small>Expanded text; historical ontology vocabulary; only ten selected queries. These labels do not validate entry-to-entry few-shot retrieval. Intervals, raw-text results and candidate details are in the report.</small></p><p>The legacy expansion changes <code>et</code> to <code>etas</code>. Review preprocessing before choosing a replacement encoder.</p></html>"
    )
    (output / "summary.html").write_text(summary, encoding="utf-8")
    print(f"Wrote {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve(), args.report.resolve())
