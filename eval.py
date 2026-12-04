"""
Evaluation script for the QASC dataset
"""

def gold_answers(questions):
    """How often both supporting facts survived ranking.

    question.gold is the set of ranks of fact1 and fact2 inside
    candidate_answers. A fact ranked past max_depth is missing from that set.
    """
    n = len(questions)
    if n == 0:
        return {"n": 0, "both_present": 0.0, "both_in_top5": 0.0, "both_first": 0.0}

    both_present = 0
    both_in_top5 = 0
    both_first = 0

    for question in questions:
        gold = question.gold
        if len(gold) < 2:
            continue
        both_present += 1
        if max(gold) < 5:
            both_in_top5 += 1
        if max(gold) < 2:
            both_first += 1

    return {
        "n": n,
        "both_present": both_present / n,
        "both_in_top5": both_in_top5 / n,
        "both_first": both_first / n,
    }


def fixed_k_recall(questions, k):
    """Fraction of questions where both gold facts are among the first k candidates."""
    n = len(questions)
    if n == 0:
        return 0.0
    hits = sum(1 for question in questions if len(question.gold) == 2 and max(question.gold) < k)
    return hits / n
    