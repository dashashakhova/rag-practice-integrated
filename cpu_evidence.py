"""EvidenceRAG short-span ranker, adapted for the optional CPU backend. No gold labels."""
import math
import re
import unicodedata

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())

# Question grammar and high-frequency function words, not topic-specific rules.
STOP = set("а и в во на по к ко с со из за для о об от до у или не ли же но то это такое как какой какая какие какое какого какую какова каково каков кто что где когда почему зачем сколько чего чем при над под между если чтобы быть будет являются является все всех весь всю вся называется называются".split())

def words(text):
    return [w for w in re.findall(r"[а-яa-z0-9]+", normalize(text)) if w not in STOP and (len(w)>1 or w.isdigit())]

def match(a,b):
    if a==b: return True
    if a.isdigit() or b.isdigit(): return False
    # Inflection-tolerant matching, not full morphological analysis.
    n=min(len(a),len(b))
    return n>=4 and a[:max(4,n-3)]==b[:max(4,n-3)]

def covered(terms,text):
    ts=words(text)
    return {t for t in terms if any(match(t,w) for w in ts)}

def spans(text,limit=520):
    # Source offsets retain exact whitespace/line breaks; do not reconstruct quotes.
    boundaries=[0]+[m.end() for m in re.finditer(r"(?<=[.!?;])(?:\s+)|\n+",text)]+[len(text)]
    boundaries=sorted(set(boundaries))
    for i,start in enumerate(boundaries[:-1]):
        for j in range(i+1,min(i+9,len(boundaries))):
            end=boundaries[j]
            if end-start>limit:
                if j==i+1:
                    # Long lines: overlapping word-bounded snippets.
                    p=start
                    while p<end:
                        q=min(end,p+limit)
                        if q<end:
                            q2=text.rfind(" ",p+limit//2,q)
                            if q2>p:q=q2
                        raw=text[p:q].strip()
                        if len(raw)>=8: yield raw
                        if q==end: break
                        p=max(p+1,q-100)
                break
            raw=text[start:end].strip()
            if len(raw)>=8: yield raw

def rank_candidates(question,hits,limit=8, reject=None):
    ordered=words(question)
    terms=set(ordered)
    if not terms:return []
    results=[]; seen=set()
    for rank,h in enumerate(hits):
        title_hits=covered(terms,h.get("document_title",""))
        chunk_hits=covered(terms,h["text"])
        for quote in spans(h["text"]):
            key=(h["chunk_id"],quote)
            if key in seen:continue
            seen.add(key)
            if reject is not None and reject(question,quote,h.get("document_title","")):continue
            m=covered(terms,quote)
            if not m:continue
            combined=m|title_hits
            coverage=len(combined)/len(terms)
            qt=words(quote)
            pairs=list(zip(ordered,ordered[1:]))
            proximity=sum(any(match(a,x) and match(b,y) for x,y in zip(qt,qt[1:])) for a,b in pairs)/max(1,len(pairs))
            # Favor informative, directly matching spans; keep title context weaker.
            score=(len(m)+0.40*len(title_hits-m)+0.10*len(chunk_hits-m))/len(terms)
            score+=0.075/(rank+1)+0.20*proximity
            # Penalize headings/question-only snippets and excess context.
            score+=0.18*min(len(quote)/240,1)
            score-=0.0002*max(0,len(quote)-350)
            if quote[-1] in ".;!":score+=0.11
            elif "|" not in quote:score-=0.08
            if re.search(r"[.\-]{8,}",quote):score-=0.16
            if quote.rstrip().endswith("?") or len(words(quote))<4:score-=0.25
            if normalize(quote)==normalize(h.get("document_title","")):score-=0.30
            results.append((score,coverage,len(m),rank,quote,h))
    results.sort(key=lambda x:(-x[0],x[3],len(x[4]),x[5]["chunk_id"],x[4]))
    out=[]
    for score,coverage,n,rank,quote,h in results:
        # Keep distinct alternatives rather than many almost identical nested windows.
        if sum(c["chunk_id"]==h["chunk_id"] for c in out)>=2:continue
        qt=set(words(quote))
        if any(c["document_id"]==h["document_id"] and len(qt & set(words(c["quote"])))/max(1,len(qt | set(words(c["quote"]))))>0.72 for c in out):continue
        out.append(dict(document_id=h["document_id"],chunk_id=h["chunk_id"],quote=quote,title=h.get("document_title",""),coverage=coverage,matched=n,score=score,terms=len(terms),source_type=h.get("source_type","local")))
        if len(out)==limit:break
    return out

def eligible_candidate(candidate):
    """Admission, not a proof of relevance: reserve the final decision for the LLM.

    Short questions retain the original strict gate. A longer question can
    describe several conditions/clauses, so require a meaningful subset rather
    than all its content words inside a single 520-character excerpt.
    """
    n = candidate["terms"]
    if n <= 0:
        return False
    strict = (candidate["matched"] >= min(2, n)
              and candidate["coverage"] >= max(1, n - 1) / n
              and candidate["score"] >= 0.58)
    partial = (n > 5 and candidate["matched"] >= max(2, math.ceil(.30 * n))
               and candidate["coverage"] >= .45 and candidate["score"] >= .46)
    return strict or partial


class ExtractiveGenerator:
    """Explicit, transparent non-LLM evidence selection; conservative heuristic."""
    mode="extractive"
    def select(self,question,candidates):
        if not candidates:return 0,{"reason":"no_matching_spans"}
        for i,c in enumerate(candidates,1):
            if eligible_candidate(c):
                return i,{"reason":"lexical_evidence","coverage":c["coverage"],"score":c["score"]}
        return 0,{"reason":"insufficient_lexical_support"}
