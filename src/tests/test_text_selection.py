from embedding.text_selection import (
    get_header_and_subentries_from_regest,
    get_text_from_regest,
)


def test_get_text_from_regest_uses_raw_text_by_default():
    regest_doc = {
        "header": "Jacobus Schut cler. Traiect. dioc.",
        "resolved_header": "Jacobus Schut clericus Traiectensis diocesis.",
        "subentries": ["par. eccl. in Aelborch"],
        "resolved_subentries": ["parochialis ecclesia in Aelborch"],
    }

    text = get_text_from_regest(regest_doc, resolved=False)

    assert text == "Jacobus Schut cler. Traiect. dioc. par. eccl. in Aelborch"


def test_get_text_from_regest_uses_resolved_text_for_embedding_when_available():
    regest_doc = {
        "header": "Jacobus Schut cler. Traiect. dioc.",
        "resolved_header": "Jacobus Schut clericus Traiectensis diocesis.",
        "subentries": ["par. eccl. in Aelborch"],
        "resolved_subentries": ["parochialis ecclesia in Aelborch"],
    }

    text = get_text_from_regest(regest_doc, resolved=True)

    assert text == "Jacobus Schut clericus Traiectensis diocesis. parochialis ecclesia in Aelborch"


def test_get_text_from_regest_falls_back_to_raw_text_for_embedding_when_unresolved():
    regest_doc = {
        "header": "Jacobus Schut cler. Traiect. dioc.",
        "subentries": ["par. eccl. in Aelborch"],
    }

    text = get_text_from_regest(regest_doc, resolved=True)

    assert text == "Jacobus Schut cler. Traiect. dioc. par. eccl. in Aelborch"


def test_get_header_and_subentries_from_regest_uses_same_selection_policy():
    regest_doc = {
        "header": "Jacobus Schut cler. Traiect. dioc.",
        "resolved_header": "Jacobus Schut clericus Traiectensis diocesis.",
        "subentries": ["par. eccl. in Aelborch"],
        "resolved_subentries": ["parochialis ecclesia in Aelborch"],
    }

    header, subentries = get_header_and_subentries_from_regest(
        regest_doc, resolved=True
    )

    assert header == "Jacobus Schut clericus Traiectensis diocesis."
    assert subentries == ["parochialis ecclesia in Aelborch"]
