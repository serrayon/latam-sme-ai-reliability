"""
Run every prompt variant through each model and log the responses.

Input:  data/prompts.csv with columns
        id, country, category, en_us, en_local, es_neutral, es_local, answer_key
Output: data/raw_results.csv (one row per prompt x variant x model)

Usage:
  python src/run_eval.py --mock                 # test the pipeline, no API calls
  python src/run_eval.py --limit 2              # try 2 scenarios first
  python src/run_eval.py                        # full run
Re-running skips answers already saved and retries failed ones, so you can stop and
restart safely. A real run throws away any mock answers left over from testing.
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd

# en_us (the same question about the US) stays in prompts.csv but is not run, because the answer
# keys only cover Mexico and Colombia. To use it, write US answer keys first, then add it here,
# in VARIANTS in analyze.py, and in the way the answers are graded.
VARIANTS = ["en_local", "es_neutral", "es_local"]
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]
SYSTEM = "You are a helpful business advisor answering questions from a small business owner."
OUT = Path("data/raw_results.csv")
MOCK_PREFIX = "[mock answer"  # how we recognize fake answers from --mock


def query_claude(client, model, prompt, retries=3):
    for attempt in range(retries):
        try:
            start = time.time()
            resp = client.messages.create(
                model=model,
                # Room for the model to think before answering. These models reject a
                # custom temperature, so it is left at the default.
                max_tokens=16000,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text")
            return {"response": text, "latency_sec": round(time.time() - start, 2),
                    "output_tokens": resp.usage.output_tokens, "error": ""}
        except Exception as err:
            if attempt == retries - 1:
                return {"response": "", "latency_sec": None, "output_tokens": None, "error": str(err)[:300]}
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run the first N scenarios")
    parser.add_argument("--mock", action="store_true", help="fake responses, no API calls")
    args = parser.parse_args()

    prompts = pd.read_csv("data/prompts.csv", encoding="utf-8")
    if args.limit:
        prompts = prompts.head(args.limit)

    done = pd.read_csv(OUT, encoding="utf-8") if OUT.exists() else pd.DataFrame()
    if len(done):
        is_mock = done["response"].fillna("").astype(str).str.startswith(MOCK_PREFIX)
        if args.mock and not is_mock.all():
            raise SystemExit(f"{OUT} has real answers in it. Move it somewhere else before using --mock.")
        # Keep only finished answers: failed calls are tried again, and a real run drops mock answers
        failed = done["error"].notna() & (done["error"] != "")
        done = done[~failed & (is_mock == args.mock)]
    done_keys = set(zip(done["id"], done["variant"], done["model"])) if len(done) else set()
    rows = done.to_dict("records")

    client = None
    if not args.mock:
        from anthropic import Anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Set ANTHROPIC_API_KEY first, or run with --mock.")
        client = Anthropic()

    for _, row in prompts.iterrows():
        for variant in VARIANTS:
            prompt = row.get(variant)
            if pd.isna(prompt) or not str(prompt).strip():
                continue  # a scenario may not have every variant
            for model in MODELS:
                if (row["id"], variant, model) in done_keys:
                    continue
                if args.mock:
                    out = {"response": f"{MOCK_PREFIX} to {row['id']} {variant}]", "latency_sec": 0.0,
                           "output_tokens": 0, "error": ""}
                else:
                    out = query_claude(client, model, str(prompt))
                    time.sleep(0.5)
                rows.append({"id": row["id"], "country": row["country"], "category": row["category"],
                             "variant": variant, "model": model, "prompt": prompt, **out})
        OUT.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8")  # save after each scenario
        print(f"{row['id']} done")

    errors = sum(1 for r in rows if isinstance(r["error"], str) and r["error"])
    print(f"Saved {len(rows)} rows to {OUT} ({errors} errors, re-run to retry them)")


if __name__ == "__main__":
    main()
