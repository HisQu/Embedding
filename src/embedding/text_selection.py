from typing import Any


def get_header_and_subentries_from_regest(
    regest_doc: dict[str, Any], resolved: bool
) -> tuple[str, list[str]]:
    """
    Extract the header and subentries used for embedding from a MongoDB regest document.

    Annotation workflows must use raw text, but embedding workflows may use
    abbreviation-resolved text when the resolved fields are present.
    """
    if resolved:
        header_text = regest_doc.get("resolved_header", regest_doc.get("header", ""))
        subentries = regest_doc.get("resolved_subentries", regest_doc.get("subentries", []))
    else:
        header_text = regest_doc.get("header", "")
        subentries = regest_doc.get("subentries", [])

    return header_text, subentries


def get_text_from_regest(regest_doc: dict[str, Any], resolved: bool) -> str:
    """
    Extract the text used for embedding from a MongoDB regest document.

    Annotation workflows must use raw text, but embedding workflows may use
    abbreviation-resolved text when the resolved fields are present.
    """
    header_text, subentries = get_header_and_subentries_from_regest(regest_doc, resolved)

    full_text = header_text
    for subentry in subentries:
        full_text += " " + subentry

    return full_text.strip()
