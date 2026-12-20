"""Automatic reference diagnostics (NOT expert factual correctness scoring).

Reference answers are never sent to /ask or used by the search/generation code.
Metrics are lexical proxies and observable validation checks for regression triage.
"""
from cpu_evidence import words, match
from answer_quality import echo_only
from generation import full_dates
from grounding import unsupported_literals
from statistics import mean

def overlap(ref, answer):
    a=set(words(ref)); b=set(words(answer)); 
    return sum(any(match(x,y) for y in b) for x in a)/len(a) if a else None

def assess(questions, rows):
    refs={q["id"]:q for q in questions}
    details=[]
    for r in rows:
        q=refs[r["id"]]
        expected=q.get("expected_status")
        ref=q.get("reference_answer","")
        answer=r.get("answer","")
        sources=r.get("sources") or []
        text=[s.get("quote") or s.get("excerpt","") for s in sources]
        expected_docs=set(q.get("expected_doc_ids") or [])
        cited_docs={s.get("doc_id") for s in sources if s.get("source_type")=="local"}
        actual_answer=r.get("status")=="answered"
        flags=[]
        if expected and r.get("status")!=expected:flags.append("status_mismatch")
        if actual_answer and echo_only(q["question"],answer):flags.append("question_echo_or_metadata")
        if actual_answer and not sources:flags.append("no_citation")
        if actual_answer and unsupported_literals(answer,text):flags.append("unsupported_literal")
        if actual_answer and full_dates(answer)-set().union(*(full_dates(t) for t in text)):flags.append("unsupported_date")
        if actual_answer and any(s.get("quote") and s["quote"] not in s.get("excerpt","") for s in sources):flags.append("quote_not_in_excerpt")
        if actual_answer and expected_docs and not expected_docs.issubset(cited_docs):flags.append("expected_citation_missing")
        coverage=overlap(ref, answer if actual_answer else "") if ref and expected=="answered" else None
        details.append({"id":r["id"],"attempt":r.get("attempt",1),"reference_term_coverage":round(coverage,4) if coverage is not None else None,"flags":flags})
    values=[d["reference_term_coverage"] for d in details if d["reference_term_coverage"] is not None]
    counts={}
    for d in details:
        for flag in d["flags"]:counts[flag]=counts.get(flag,0)+1
    return {"method":"Automatic lexical reference coverage and observable checks, not an expert 0/1/2 grade",
            "reference_labeled_responses":len(values),"mean_reference_term_coverage":round(mean(values),4) if values else None,
            "flag_counts":counts,"rows":details}
