"""
Evaluation script for the QASC dataset
"""

import pandas as pd

def gold_answers(questions):

    n = len(questions)
    if n == 0:
        return {"n": 0, "both_present": 0, "both_in_top5": 0, "both_first:": 0}

    both_present = 0
    both_in_top5 = 0
    both_first = 0

    for question in questions:
        gold = question.gold_answer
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
    