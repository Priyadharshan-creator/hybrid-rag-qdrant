import re

from .config import settings
from .text import content_terms

ABSTAIN_MSG = "I could not find this in the documents."

SYSTEM = ("You answer questions using ONLY the numbered context passages. "
          "Cite sources like [1] after each claim. If the passages do not contain the answer, "
          f"reply exactly: {ABSTAIN_MSG}")


def build_prompt(question, passages):
    ctx = "\n\n".join(f"[{i + 1}] ({p['title']}, page {p['page']})\n{p['text']}"
                      for i, p in enumerate(passages))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def extractive_answer(question, passages):
    """No-LLM fallback: return the best matching sentence with a citation."""
    q = set(content_terms(question))
    best, best_s, best_i = "", -1.0, 0
    for i, p in enumerate(passages):
        for s in re.split(r"(?<=[.!?])\s+|\n+", p["text"]):
            terms = set(content_terms(s))
            sc = len(q & terms) / (len(q) or 1)
            if sc > best_s:
                best, best_s, best_i = s.strip(), sc, i
    return f"{best} [{best_i + 1}]"


def llm_answer(question, passages):
    if settings.llm_backend == "gateway":
        from openai import OpenAI
        client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key or "none")
        r = client.chat.completions.create(
            model=settings.llm_model, temperature=0,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": build_prompt(question, passages)}])
        return r.choices[0].message.content.strip()
    return extractive_answer(question, passages)


def citations(answer, passages):
    nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    return [{"n": n, "doc_id": passages[n - 1]["doc_id"], "page": passages[n - 1]["page"],
             "title": passages[n - 1]["title"]} for n in nums if 1 <= n <= len(passages)]
