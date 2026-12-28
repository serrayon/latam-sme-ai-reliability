# The Cross-Lingual Reliability Gap in Latin American Small-Business AI Advice

Do AI models give small-business owners in Mexico and Colombia less reliable answers when they ask in Spanish, especially in local, everyday Spanish?

**Status:** pilot study in progress.

## Why it matters

Small businesses in Latin America increasingly ask AI tools about taxes, hiring and fraud. If models invent local rules or misread regional Spanish, the risk and cost fall on owners who can least afford mistakes.

## Method

- 30 scenarios in Mexico and Colombia across tax and compliance, labor and hiring, and fraud prevention.
- Each scenario is asked three ways: English about the local country (en_local), neutral Spanish (es_neutral), and local colloquial Spanish (es_local). That makes 180 answers from the two models.
- `data/prompts.csv` also holds a US version of each question (en_us). The pilot does not run it, because the answer keys only cover Mexico and Colombia.
- Responses from two Claude models are graded blind against an answer key built from official sources (SAT, DIAN, labor law, Banxico, Nequi), on institutional accuracy, appropriate caution, and dialect fit.
- Paired comparisons across variants (Wilcoxon signed-rank, McNemar), plus agreement between my grades and an AI judge (Cohen's kappa).

## Results

To be added.

## Limitations

I am not a tax or legal professional. Answer keys are built from official sources, and the study measures whether models get verifiable facts right, not full legal advice.

## Run it

```bash
pip install -r requirements.txt
python src/run_eval.py --mock      # test without API calls
python src/run_eval.py --limit 2   # try two scenarios (needs ANTHROPIC_API_KEY)
python src/run_eval.py             # full run

python src/make_grading_sheet.py   # blind sheet to grade: data/grading_sheet.csv
python src/run_judge.py --mock     # test the AI judge without API calls
python src/run_judge.py            # AI judge grades the same sheet: data/ai_judge_grades.csv
python src/analyze.py --mock       # test the analysis with random grades
python src/analyze.py              # real analysis once grading is done
```

`analyze.py` writes `results/summary.md`, `results/paired_tests.csv`, `results/judge_agreement.csv` (when `data/ai_judge_grades.csv` exists) and three charts in `charts/`.
