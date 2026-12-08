"""Integration tests for ChromaDB RAG indexing, strict patient isolation, and insufficient evidence."""

from preconsulta.rag_service import get_rag_service


def test_rag_strict_patient_isolation_and_insufficient_evidence():
    rag = get_rag_service()
    query = (
        "Antecedentes de neumonía, infección pulmonar o respiratoria, "
        "EPOC, asma, bronquitis o radiografía de tórax."
    )

    # P-0217: relevant respiratory history mixed with irrelevant notes
    res_a = rag.retrieve("P-0217", query)
    assert res_a.evidence_status == "sufficient"
    assert all(n.patient_id == "P-0217" for n in res_a.retrieved_notes)
    assert any(n.note_id == "N-2023-0412" for n in res_a.retrieved_notes)
    assert all(n.note_id not in {"N-2024-0311", "N-2022-0814"} for n in res_a.retrieved_notes)

    # P-0388: only non-respiratory notes -> insufficient
    res_b = rag.retrieve("P-0388", query)
    assert res_b.evidence_status == "insufficient"
    assert len(res_b.retrieved_notes) == 0
    assert len(res_b.discarded_notes) == 3

    # P-0502: strict isolation (must never leak P-0217 notes)
    res_d = rag.retrieve("P-0502", query)
    assert all(n.patient_id == "P-0502" for n in res_d.retrieved_notes)
    assert all(n.note_id != "N-2023-0412" for n in res_d.retrieved_notes)

    # P-0720: brand-new patient with 0 notes
    res_empty = rag.retrieve("P-0720", query)
    assert res_empty.evidence_status == "no_history"
    assert res_empty.total_patient_notes == 0
