# FraudGuard AI
A CPU-first Python backend for investigating simulated transfers. The objective is to prioritize human review while making false alarms, missed fraud and the origin of each claim visible. It cannot move funds or change account state. No frontend.

```mermaid
flowchart TD
  A[PaySim or generated CSV] --> B[Validate and order by hour]
  B --> C[Temporal features and model selection]
  B --> D[(SQLite history)]
  C --> E[Calibrated score and SHAP]
  D --> E
  F[FastAPI] --> E
  F --> G[LangGraph]
  G --> E
  G --> H[Prior activity and NetworkX]
  D --> H
  G --> I[FAISS policy search]
  I --> J[Evidence report]
  H --> J
  E --> J
```

## PaySim release
[Full evaluation and limitations](evaluation/paysim/README.md) • [Metrics](evaluation/paysim/metrics.json) • [Plots](evaluation/paysim/evaluation.png)

This release adds the --paysim training profile. The generated demo below remains available for fast testing. GitHub contains aggregate results and code only. In the private package, the trained estimator, probability calibrator and operating thresholds are in runs/paysim/model.joblib. Use only a trusted local copy.

## Run from Windows PowerShell
Use a new output folder for each training run. Run these commands inside the extracted project. No activation script or API key is needed.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py train.py data/sample_transactions.csv runs/demo
& $py -m pytest -q
& $py benchmark.py
& $py network_audit.py
& $py -m uvicorn main:create_app --factory --host 127.0.0.1 --port 8000
```

In a second terminal use the following requests.

```powershell
$base = "http://127.0.0.1:8000"
$tx = @{step=241; type="TRANSFER"; amount=65000; nameOrig="C123"; nameDest="C77"}
Invoke-RestMethod "$base/predict" -Method Post -ContentType application/json -Body ($tx | ConvertTo-Json)
$tx.transaction_id="demo-001"
$tx.deep=$true
Invoke-RestMethod "$base/investigate" -Method Post -ContentType application/json -Body ($tx | ConvertTo-Json) | ConvertTo-Json -Depth 8
Invoke-RestMethod "$base/policy" -Method Post -ContentType application/json -Body '{"question":"What is the dispute handling process?"}'
```

## Use the bundled trained model
For the private ZIP, install dependencies using the first three commands above. Place the original archive.zip in Downloads. Run the restore command once to rebuild account history from the verified archive. This takes no additional model training. Set FRAUD_RUN in every new server terminal.

```powershell
& $py restore_history.py "$HOME\Downloads\archive.zip" runs/paysim
$env:FRAUD_RUN="runs/paysim"
& $py -m uvicorn main:create_app --factory --host 127.0.0.1
```

Use the example requests with step=744 for the next simulated hour. To check serving consistency and recompute all test metrics, run the following from the project directory with the server stopped.

```powershell
& $py audit_paysim.py "$HOME\Downloads\archive.zip" runs/paysim
```

## Train on PaySim
Download the [original synthetic mobile money dataset](https://www.kaggle.com/datasets/ealaxi/paysim1). Supply a ZIP with one CSV or the CSV itself. Keep the labels, original order, balances and account strings intact. Keep raw data outside Git. Stop the server before switching runs.

```powershell
& $py train.py "$HOME\Downloads\archive.zip" runs/paysim --paysim --beta 2
$env:FRAUD_RUN="runs/paysim"
& $py -m uvicorn main:create_app --factory --host 127.0.0.1
```

For an exploratory run on limited RAM use --fraction 0.1 with its own folder. Chunked parsing still retains selected rows in RAM. Sampling reduces history coverage. Use the complete dataset for final evaluation. To return to the demo remove the FRAUD_RUN environment variable. The benchmark and network audit are for the bundled demo only.

## How the demo model works
1. transactions.py validates required fields and rejects missing values. Labels are targets only. The existing rule flag and post-payment balances could reveal decisions or outcomes. Even opening balances are excluded conservatively to avoid simulator shortcuts. IDs link history but never enter the estimator. Absolute time orders events. Each receiver count subtracts the current hourly group from the cumulative total. No same-hour or later information is visible. The fixture generator uses stochastic labels and illustrative balances, not a balanced ledger.
2. train.py uses approximate 45/15/12/12/16 percent windows with entire steps kept together. Train a pilot on the first window. Among the next window's transactions, double the training weight of legitimate examples scoring in the top 5% for one candidate. This teaches the model about false alarms without training on validation or test errors.
3. Fit weighted logistic regression, a balanced random forest and three regularized histogram XGBoost variants on the first 60%. Select by validation average precision. Candidate metrics at 0.5 are diagnostics. Fit a sigmoid on held-out log odds and choose the review threshold by validation F2 on the calibration window. F2 emphasizes recall. Set --beta 0.5 or 1 for different priorities before testing. Medium begins at half the review threshold and Critical halfway from that threshold to one. These two boundaries are heuristic. Only High and Critical set flagged.
4. Freeze the choice before testing. metrics.json includes a file digest, window counts, average precision, trapezoidal PR area, ROC area, calibration error via Brier score and confusion counts. errors.csv separates misses from false alarms by type. Do not optimize against this test period. A future iteration needs fresh holdout data.
5. evidence.py uses the same feature function with a parameterized earlier-hour count. SHAP explains the underlying raw margin for XGBoost or logistic regression and class probability for the forest. Contributions are associations, not calibrated probability points or evidence of intent. The model artifact stores estimator, sigmoid and thresholds. The feature code is versioned with Git.

## Investigation and retrieval
main.py validates requests and runs an acyclic LangGraph workflow. Score and SQL tools run first. Elevated scores, unusual sender amounts or deep=true trigger graph analysis. Retrieval and reporting follow. Tool failures are recorded. Evidence is capped at 200 earlier events touching either account. NetworkX calculates weighted PageRank, degrees, components and Louvain groups on that neighborhood only. A high fan-in or repeated pair is an exploratory review hint. The graph is not trained on fraud labels.

retrieval.py splits seven synthetic policy entries by paragraph, normalizes vectors and searches a local FAISS inner-product index. The offline default is lexical TF-IDF. For optional semantic retrieval install sentence-transformers and set EMBEDDING_DIR to a local SentenceTransformer model folder such as all-MiniLM-L6-v2. For local model-assisted policy selection start Ollama and set OLLAMA_MODEL to an installed model name. Restart the service. Ollama can select retrieved IDs only. Answers quote the corresponding stored excerpts. Unknown IDs cannot add text. No official financial rules are represented. Retrieval can miss paraphrases or return irrelevant text. The prompt filter is a convenience. The principal safeguards are read-only tools, restricted outputs and no payment integration.

## Reproducible demo evidence
See evaluation/ for the saved charts, metrics and audits. Linux Python 3.12, CPU XGBoost 3.2.0. Direct Windows Python 3.11 wheel availability checked. Native Windows execution, optional neural embeddings, and Ollama remain unverified.

| Generated data only | Result |
|---|---:|
| Total transactions | 24,000 |
| Test events / frauds | 3,900 / 89 |
| Selected model | XGBoost depth 3 |
| Validation AP, winner / forest / hard negatives | 0.12996 / 0.12976 / 0.11083 |
| Test AP / ROC-AUC | 0.07568 / 0.73323 |
| Precision / recall | 12.95% / 28.09% |
| TP / FP / FN / TN | 25 / 168 / 64 / 3,643 |
| Raw / calibrated Brier score | 0.03988 / 0.02173 |

The margin over the forest is tiny. Hard-negative weighting underperformed. Calibration improved squared probability error but the detector missed 64 frauds. These results support a software demonstration only.

59 pytest checks cover validation, unsupported questions, tool failures, injection attempts, timestamps and citations. benchmark.py evaluates 50 seeded deep investigations. The expected tool order, receiver count independently computed from CSV, T03 inclusion, allowed review action and completion checks each passed 50/50. Average latency was 18.3 ms here excluding startup. Unsupported means an incorrect non-null count only. This narrow check cannot measure general hallucinations. Graph rules flagged 45 cases versus three model alerts, including all three. Frequent recipients can be ordinary merchants. The optional LLM and retrieval-plus-LLM baselines get the transaction with no SQL access and are evaluated only when configured. No results are claimed for those modes.

## Limits and next steps
Local simulation only. No authentication, live ingestion or durable case store. Bind to localhost. Load only trusted self-trained joblib files. History is a frozen snapshot. For historical replay, model weights are forward-valid only after calibration ends. Earlier queries are debugging examples. No delayed-label simulation. Before wider use evaluate drift, review capacity, rolling validation, graph thresholds and separate calibration and operating-point windows.

The private ZIP includes history.bundle alongside the source. To reconstruct the local commits run from the project directory:
```powershell
git clone history.bundle ../FraudGuard-history
```
See INTERVIEW.md for a walkthrough and practice questions.
