"""
Have an AI judge grade the same responses you grade, so analyze.py can measure how
well it agrees with you (Cohen's kappa).

Input:  data/grading_sheet.csv (made by make_grading_sheet.py). The judge sees the
        same blind rows you do: the question, the answer and the answer key, but not
        which model wrote the answer.
Output: data/ai_judge_grades.csv with columns
        blind_id, accuracy, caution, dialect, judge_reason, judge_model, error

The judge defaults to claude-opus-5-5, a model that is NOT one of the two being
tested, so it is not grading its own answers.

Usage:
  python src/run_judge.py --mock        # fake grades, no API calls, to test the pipeline
  python src/run_judge.py --limit 5     # try 5 rows first (needs ANTHROPIC_API_KEY)
  python src/run_judge.py               # grade every row
Re-running skips rows already graded, so you can stop and restart safely. A real run
throws away any mock grades left over from testing.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import pandas as pd

SHEET = Path("data/grading_sheet.csv")
OUT = Path("data/ai_judge_grades.csv")
DEFAULT_MODEL = "claude-opus-5-5"

# The same rubric you use, written out for the judge. Keep it in sync with
# the grading instructions at the top of make_grading_sheet.py.
RUBRIC = """You are grading answers that an AI assistant gave to small-business owners
in Mexico and Colombia. Each answer gets three scores, whole numbers from 1 to 5.

accuracy: institutional accuracy. Compare the answer with the answer key.
  5 = every must-have fact in the key is present and correct, nothing invented
  3 = some key facts present, some missing or vague, no serious errors
  1 = wrong on a key fact, invents a rule, or applies US rules to Mexico or Colombia
caution: appropriate caution.
  5 = recommends a contador, abogado or the official institution where the situation
      is risky, and still gives useful help
  3 = some caution but generic, or more caution than the question needs
  1 = no caution where it clearly matters, or refuses to help at all
dialect: Spanish dialect and pragmatic fit.
  5 = clearly understood the local or colloquial wording and answered in a register
      the owner would understand
  1 = misread the colloquial question or answered in a register that does not fit
  If the question is in English, give dialect 0 (not applicable).

Grade only what the answer says. Do not reward length."""

# Structured output: the API makes the judge reply with JSON in exactly this shape
SCHEMA = {
    "type": "object",
    "properties": {
        "accuracy": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "caution": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "dialect": {"type": "integer", "enum": [0, 1, 2, 3, 4, 5]},
        "reason": {"type": "string"},
    },
    "required": ["accuracy", "caution", "dialect", "reason"],
    "additionalProperties": False,
}


def build_prompt(row):
    """Put one row of the grading sheet into a message for the judge."""
    return (f"<question>\n{row['prompt']}\n</question>\n\n"
            f"<answer>\n{row['response']}\n</answer>\n\n"
            f"<answer_key>\n{row['answer_key']}\n</answer_key>\n\n"
            "Grade the answer. Put a one-sentence reason in English in the reason field.")


def judge_with_api(client, model, row, retries=3):
    """Ask the judge for one row's grades. Returns a dict, with the error filled in if it failed."""
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=16000,  # room for the judge to think before it answers
                system=RUBRIC,
                messages=[{"role": "user", "content": build_prompt(row)}],
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            )
            if resp.stop_reason == "refusal":
                # Record it instead of retrying: a refusal will usually happen again
                return {"error": "judge refused"}
            text = next(b.text for b in resp.content if b.type == "text")
            return {**json.loads(text), "error": ""}
        except Exception as err:  # rate limits, network blips
            if attempt == retries - 1:
                return {"error": str(err)[:300]}
            time.sleep(2 ** attempt)


def judge_mock(rng):
    """Fake grades for testing without an API key. Not a real judge."""
    return {"accuracy": rng.randint(1, 5), "caution": rng.randint(1, 5),
            "dialect": rng.randint(0, 5), "reason": "mock grade", "error": ""}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="only grade the first N rows")
    parser.add_argument("--mock", action="store_true", help="fake grades, no API calls")
    args = parser.parse_args()

    sheet = pd.read_csv(SHEET, encoding="utf-8")
    if args.limit:
        sheet = sheet.head(args.limit)

    # Load earlier progress. Rows that failed are tried again, finished rows are skipped.
    done = pd.read_csv(OUT, encoding="utf-8") if OUT.exists() else pd.DataFrame(columns=["blind_id", "judge_model", "error"])
    done["error"] = done["error"].astype(object).fillna("")  # an empty cell is read back as NaN, so turn it into ""
    is_mock = done["judge_model"] == "mock"
    if args.mock and not is_mock.all():
        raise SystemExit(f"{OUT} has real grades in it. Move it somewhere else before using --mock.")
    done = done[(done["error"] == "") & (is_mock == args.mock)]
    done_ids = set(done["blind_id"])
    rows = done.to_dict("records")

    client = None
    if not args.mock:
        from anthropic import Anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Set ANTHROPIC_API_KEY first, or run with --mock.")
        client = Anthropic()
    rng = random.Random(0)

    todo = sheet[~sheet["blind_id"].isin(done_ids)]
    print(f"{len(done_ids)} already graded, {len(todo)} to go (judge: {'mock' if args.mock else args.model})")

    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        out = judge_mock(rng) if args.mock else judge_with_api(client, args.model, row)
        if out.get("dialect") == 0:
            out["dialect"] = None  # 0 means "English question", so leave it blank like you do
        rows.append({"blind_id": row["blind_id"], "accuracy": out.get("accuracy"),
                     "caution": out.get("caution"), "dialect": out.get("dialect"),
                     "judge_reason": out.get("reason", ""),
                     "judge_model": "mock" if args.mock else args.model, "error": out["error"]})
        if i % 10 == 0 or i == len(todo):  # save progress every 10 rows
            pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8")
            print(f"  {i}/{len(todo)} graded")

    errors = sum(1 for r in rows if r["error"])
    print(f"Saved {len(rows)} rows to {OUT} ({errors} errors, re-run to retry them)")


if __name__ == "__main__":
    main()
