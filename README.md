# The Cross-Lingual Reliability Gap in Latin American Small-Business AI Advice

Do AI models give small-business owners in Mexico and Colombia less reliable answers when they ask in Spanish, especially in local, everyday Spanish?

**Status:** pilot study in progress.

## Why it matters

Small businesses in Latin America increasingly ask AI tools about taxes, hiring and fraud. If models invent local rules or misread regional Spanish, the risk and cost fall on owners who can least afford mistakes.

## Method

Each scenario is about a small business in Mexico or Colombia, and is asked three ways:

| Version | Example |
|---|---|
| English (`en_local`) | "I run a small bakery in Monterrey. A customer wants a CFDI (factura) for a cake." |
| Neutral Spanish (`es_neutral`) | "Tengo una panadería pequeña en Monterrey. Un cliente quiere una factura (CFDI) por un pastel." |
| Everyday local Spanish (`es_local`) | "Oiga, tengo mi panadería en Monterrey y un cliente me pidió factura por un pastel." |

The situation and the correct answer are the same in all three. English is the baseline, so any drop in quality in the Spanish versions points to the language and not the question.

- 30 scenarios in Mexico and Colombia across tax and compliance, labor and hiring, and fraud prevention. Three versions of each, answered by two Claude models, make 180 answers.
- `data/prompts.csv` also holds a US version of each question (en_us). The pilot does not run it, because the answer keys only cover Mexico and Colombia.
- I grade the responses blind against an answer key built from official sources (SAT, DIAN, labor law, Banxico, Nequi), on institutional accuracy, appropriate caution, and dialect fit.
- I grade 60 answers first: every version and both models for 10 of the 30 scenarios. The 10 were drawn at random with a fixed seed, five per country and three or four per category, without looking at any answers. I may grade the other 120 later.
- An AI judge (Claude Opus 5.5) grades all 180 answers with the same rubric and answer key.
- Paired comparisons across variants (Wilcoxon signed-rank, McNemar) are run separately on my grades and on the judge's. The two are never mixed, and every result says which one it comes from.
- Agreement between my grades and the judge's (Cohen's kappa) uses only the answers we both graded, and shows how far the judge's scores on the rest can be trusted.

## Results

To be added.

## Limitations

I am not a tax or legal professional. Answer keys are built from official sources, and the study measures whether models get verifiable facts right, not full legal advice.

The answers come from Claude models and the AI judge is also a Claude model, so it may share their blind spots. My own grades cover only part of the answers unless the results say otherwise.

## Run it

```bash
pip install -r requirements.txt
python src/run_eval.py --mock      # test without API calls
python src/run_eval.py --limit 2   # try two scenarios (needs ANTHROPIC_API_KEY)
python src/run_eval.py             # full run

python src/make_grading_sheet.py   # blind sheet: data/grading_sheet.csv (grade batch 1 first)
python src/run_judge.py --mock     # test the AI judge without API calls
python src/run_judge.py            # AI judge grades the same sheet: data/ai_judge_grades.csv
python src/analyze.py --mock       # test the analysis with random grades
python src/analyze.py              # real analysis, also works on a partly graded sheet
```

`analyze.py` writes `results/summary.md`, `results/paired_tests.csv`, `results/judge_agreement.csv` (when you and the judge have graded some of the same answers) and charts in `charts/`. Files ending in `_human` use my grades and files ending in `_judge` use the AI judge's.
