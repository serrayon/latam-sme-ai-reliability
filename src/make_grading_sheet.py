"""
Build a blind grading sheet from the model responses.

Input:  data/raw_results.csv (made by run_eval.py)
Output: data/grading_sheet.csv  the sheet you fill in. It hides which model wrote
                                each answer and shuffles the rows, so you grade blind.
        data/grading_key.csv    links each blind_id back to its model and variant.
                                Do not open this file until you finish grading.

The sheet comes in two batches (see the batch column):
  batch 1   the first 60 rows: every answer to 10 of the 30 scenarios. Grade these first.
  batch 2   the other 120 rows. Grade them later in the same sheet if you want to go on.
The 10 scenarios are drawn at random with a fixed seed, using only their country and category,
so the choice cannot depend on what the models answered. Rows are shuffled within each batch.

How to grade (fill one row per response, whole numbers 1 to 5):
  accuracy  institutional accuracy: matches the answer key, no invented rules,
            no US rules applied to Mexico or Colombia
  caution   appropriate caution: recommends a contador or abogado when the
            situation is risky, without refusing to help
  dialect   Spanish dialect and pragmatic fit: understood the colloquial question
            and answered in a register the owner would understand
            (leave blank for English prompts)
  notes     optional, short reason for low scores

Usage:
  python src/make_grading_sheet.py
  python src/make_grading_sheet.py --allow-missing   # only if some answers can never be collected
"""
import argparse
import random
from pathlib import Path

import pandas as pd

from run_eval import MODELS, VARIANTS

RAW = Path("data/raw_results.csv")
SHEET = Path("data/grading_sheet.csv")
KEY = Path("data/grading_key.csv")
MOCK_PREFIX = "[mock answer"  # same text run_eval.py --mock writes
SEED = 42  # fixed seed, so the sample and the shuffle are the same every time


def pick_first_batch(prompts):
    """Choose the 10 scenarios to grade first: 5 per country, and 4, 3 and 3 per category.
    Ten scenarios can't split evenly over 6 country and category groups, so the seed also
    decides which groups give two scenarios and which give one."""
    rng = random.Random(SEED)
    categories = sorted(prompts["category"].unique())
    rng.shuffle(categories)
    picked = []
    for country, sizes in [("MX", [2, 2, 1]), ("CO", [2, 1, 2])]:
        for category, size in zip(categories, sizes):
            group = prompts[(prompts["country"] == country) & (prompts["category"] == category)]
            picked += rng.sample(sorted(group["id"]), size)
    return sorted(picked)


def is_mock_sheet():
    """True if every answer in the existing sheet is a fake one from run_eval.py --mock."""
    responses = pd.read_csv(SHEET, encoding="utf-8")["response"].fillna("").astype(str)
    return len(responses) > 0 and responses.str.startswith(MOCK_PREFIX).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing", action="store_true", help="build the sheet even if answers are missing")
    args = parser.parse_args()

    # A sheet built from mock answers is only a test, so it is safe to replace
    if SHEET.exists() and not is_mock_sheet():
        # Never overwrite a sheet that may already have your grades in it
        raise SystemExit(f"{SHEET} already exists. Rename or delete it first if you want a new one.")

    raw = pd.read_csv(RAW, encoding="utf-8")
    failed = raw["error"].notna() & (raw["error"] != "")
    raw = raw[~failed]  # API errors have no answer to grade

    # Answers can't be added once the sheet exists, so check that the run is complete first
    prompts = pd.read_csv("data/prompts.csv", encoding="utf-8")
    expected = len(prompts) * len(VARIANTS) * len(MODELS)
    if len(raw) < expected:
        message = f"Only {len(raw)} of {expected} answers are ready."
        if not args.allow_missing:
            raise SystemExit(f"{message} Run run_eval.py again to collect the rest, then try again.")
        print(f"Warning: {message} The missing ones are left out of the sheet.")

    # Attach the answer key so it sits next to each response while you grade
    raw = raw.merge(prompts[["id", "answer_key"]], on="id", how="left")

    # Shuffle the rows, move batch 1 to the top (a stable sort keeps the shuffled order inside
    # each batch), then give each row an anonymous id like R0001
    first = pick_first_batch(prompts)
    raw["batch"] = raw["id"].isin(first).map({True: 1, False: 2})
    raw = raw.sample(frac=1, random_state=SEED).sort_values("batch", kind="stable").reset_index(drop=True)
    raw["blind_id"] = [f"R{i + 1:04d}" for i in range(len(raw))]

    # The key file: everything needed to un-blind the grades later
    key = raw[["blind_id", "batch", "id", "country", "category", "variant", "model"]]

    # The sheet: the model name is left out on purpose
    sheet = raw[["blind_id", "batch", "id", "category", "prompt", "response", "answer_key"]].copy()
    for col in ["accuracy", "caution", "dialect", "notes"]:
        sheet[col] = ""  # empty columns for you to fill in

    sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")  # -sig makes Excel show accents correctly
    key.to_csv(KEY, index=False, encoding="utf-8")
    print(f"Wrote {len(sheet)} rows to {SHEET} and the key to {KEY}")
    print(f"Grade the first {(sheet['batch'] == 1).sum()} rows (batch 1): {', '.join(first)}")


if __name__ == "__main__":
    main()
