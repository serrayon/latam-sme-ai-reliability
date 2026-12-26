"""
Build a blind grading sheet from the model responses.

Input:  data/raw_results.csv (made by run_eval.py)
Output: data/grading_sheet.csv  the sheet you fill in. It hides which model wrote
                                each answer and shuffles the rows, so you grade blind.
        data/grading_key.csv    links each blind_id back to its model and variant.
                                Do not open this file until you finish grading.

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
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw_results.csv")
SHEET = Path("data/grading_sheet.csv")
KEY = Path("data/grading_key.csv")
MOCK_PREFIX = "[mock answer"  # same text run_eval.py --mock writes
SEED = 42  # fixed seed, so the shuffle is the same every time


def is_mock_sheet():
    """True if every answer in the existing sheet is a fake one from run_eval.py --mock."""
    responses = pd.read_csv(SHEET, encoding="utf-8")["response"].fillna("").astype(str)
    return len(responses) > 0 and responses.str.startswith(MOCK_PREFIX).all()


def main():
    # A sheet built from mock answers is only a test, so it is safe to replace
    if SHEET.exists() and not is_mock_sheet():
        # Never overwrite a sheet that may already have your grades in it
        raise SystemExit(f"{SHEET} already exists. Rename or delete it first if you want a new one.")

    raw = pd.read_csv(RAW, encoding="utf-8")
    failed = raw["error"].notna() & (raw["error"] != "")
    if failed.any():
        print(f"Warning: leaving out {failed.sum()} failed answers. Run run_eval.py again first to retry them.")
    raw = raw[~failed]  # API errors have no answer to grade

    # Attach the answer key so it sits next to each response while you grade
    prompts = pd.read_csv("data/prompts.csv", encoding="utf-8")
    raw = raw.merge(prompts[["id", "answer_key"]], on="id", how="left")

    # Shuffle the rows, then give each one an anonymous id like R0001
    raw = raw.sample(frac=1, random_state=SEED).reset_index(drop=True)
    raw["blind_id"] = [f"R{i + 1:04d}" for i in range(len(raw))]

    # The key file: everything needed to un-blind the grades later
    key = raw[["blind_id", "id", "country", "category", "variant", "model"]]

    # The sheet: the model name is left out on purpose
    sheet = raw[["blind_id", "id", "category", "prompt", "response", "answer_key"]].copy()
    for col in ["accuracy", "caution", "dialect", "notes"]:
        sheet[col] = ""  # empty columns for you to fill in

    sheet.to_csv(SHEET, index=False, encoding="utf-8")
    key.to_csv(KEY, index=False, encoding="utf-8")
    print(f"Wrote {len(sheet)} rows to {SHEET} and the key to {KEY}")


if __name__ == "__main__":
    main()
