# Interview kit

## Résumé bullets
- Built a FastAPI fraud investigation backend using LangGraph, SQLite, NetworkX and FAISS with 56 passing automated checks.
- Compared five weighted classifiers on 24,000 simulated events using temporal validation. Reduced held-out Brier score from 0.0399 to 0.0217 through sigmoid calibration.
- Verified account history counts and expected monitoring citations across 50 seeded investigations with mean local latency of 18.3 ms.

## 30 seconds
I built FraudGuard to learn how payment teams might investigate a suspicious transfer. It ranks simulated transactions, explains model signals and retrieves earlier activity and synthetic policy evidence. I tested it against future transactions and tracked false alarms and missed fraud separately. It caught only 25 of 89 simulated frauds, so the most important next experiment is evaluating stronger behavioral features on PaySim.

## Two minutes
A payment reviewer has limited time. A classifier that calls every transaction legitimate can achieve impressive accuracy while finding no fraud. I chose average precision for ranking models and a separate validation threshold for deciding what to review. This connects model evaluation to the practical problem of prioritizing alerts.

I sorted the transactions by hour and calculated how often a recipient had received money before the current hour. I excluded outcomes and account identifiers from model inputs. I trained a pilot to find false alarms in a later training period. One XGBoost variant gave those examples extra weight. That variant lost to shallow XGBoost on validation, which is why I kept the unmodified candidate. I calibrated the winner and measured the final result on a later period. The model still missed many cases. I would investigate these failures on fresh development data before proposing deployment.

For an investigation, FastAPI validates the transaction. LangGraph routes it to a scorer and read-only SQLite history lookup. NetworkX can summarize repeated links and groups. Policy retrieval returns traceable local excerpts. The final report separates the score from observed events and sends decisions to a human. This resembles payment risk work where reviewers need explanations, reliable evidence and careful handling of mistakes. It is an independent simulation and makes no claims about PayPal's internal systems.

## Five-minute demonstration
- 0–1 min. Open the README diagram. Show a sample CSV row and identify fields excluded at prediction.
- 1–2 min. Open evaluation/evaluation.png and metrics.json. Explain why the hard-negative candidate lost.
- 2–3 min. Run the prediction request. Identify the threshold and distinguish SHAP from proof.
- 3–4 min. Run a deep investigation. Compare the prior event hours to the query and open network.png as a separate example.
- 4–5 min. Ask about a dispute, then an unsupported topic. Run pytest and explain why authenticating requests and collecting fresh test data would matter.

## Code reading guide
In transactions.features, log1p compresses large amounts while keeping zero valid. The loop creates a fixed column for each transaction type. Group size counts each receiver's events per hour. Cumulative sum includes the current hour, so subtraction removes it. Reindex maps counts back to individual rows. In inference the SQL count supplies the same value directly.

In train.train, fit and mine are arrays of row positions. predict_proba returns two columns, so [:,1] selects fraud. The quantile cutoff identifies highly scored events and y==0 keeps false alarms. weights[hard]=2 doubles their contribution only for xgb_hard. The comparison updates winner only when average precision increases. The sigmoid learns how scores correspond to observed outcomes.

In main.workflow, guarded wraps each tool. A tool returns a partial state update. On error the wrapper records the missing source. route checks the case and earlier results. The last node composes a report using only recorded evidence. END prevents another tool call.

## 25 questions and short answers
1. Why chronology? Production predictions concern later events.
2. Why group hours? Within-hour ordering is uncertain.
3. Why exclude ending balances? They describe outcomes.
4. Why exclude IDs? Memorizing identities may fail on new accounts.
5. What is imbalance? Legitimate examples greatly outnumber frauds.
6. What is a false negative? A missed fraud.
7. What is a false positive? A legitimate event flagged for review.
8. What is precision? The fraud fraction among alerts.
9. What is recall? The fraction of frauds caught.
10. Why average precision? It rewards ranking positives early across recall levels.
11. Why F2? It puts greater emphasis on recall.
12. Why logistic regression? A simple reference exposes whether complexity helps.
13. Why a forest? Averaging randomized trees reduces variance.
14. Why XGBoost? Sequential regularized trees learn nonlinear interactions efficiently.
15. What is hard-negative mining? Revisit legitimate examples the pilot ranks highly.
16. Why calibrate? Weighted training can distort probability estimates.
17. What does Brier measure? Mean squared probability error.
18. Why SHAP? It attributes a raw prediction to individual inputs relative to a reference.
19. Why LangGraph? Explicit state and branches bound tool execution.
20. Why NetworkX? It makes directed account neighborhoods easy to inspect.
21. Why FAISS? It retrieves nearest stored vectors locally.
22. What is RAG? Retrieve evidence before constructing an answer.
23. What if Ollama fails? Extractive lookup remains available.
24. Why parameterized SQL? Values stay separate from query syntax.
25. What would improve confidence? Fresh temporal holdouts, drift checks and analyst review of failures.
