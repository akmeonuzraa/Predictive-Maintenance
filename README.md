# Predictive Maintenance for Truck Fleets, with Explainable Alerts

> **Fleet managers lose money to unplanned truck breakdowns; our app predicts failures and tells the mechanic what to do, in French or Arabic.**

Every feature, slide and line of code must serve this sentence. If it doesn't, it's cut.

## 1. Who is the user?

| | |
|---|---|
| **Primary** | **Fleet manager** of a Moroccan road-transport company (20-100 trucks). Decides which trucks go to the workshop, and when. |
| **Secondary** | **Mechanic / workshop lead.** Receives the work order and acts on it. Reads French or Arabic, not data science. |

## 2. What hurts?

- A breakdown on the road means towing, a late delivery, a penalty, a stranded driver and an angry client.
- Scheduled maintenance is blind: trucks are serviced too early (wasted money) or too late (breakdown).
- Existing alerts say *"something is wrong"* but not **why** or **what to do**, so nobody trusts or acts on them.

**Cost assumption (editable, shown on the evidence slide):** unplanned breakdown ≈ 15,000 MAD vs. preventive inspection ≈ 800 MAD. These are hypotheses, not measured data.

## 3. What do we deliver?

A Streamlit MVP with three things:

1. **Fleet table** sorted by failure risk, so the manager sees which truck to inspect first.
2. **Vehicle view**: risk score, top 3 drivers (SHAP), and a generated **work order** (severity, probable cause, recommended action, urgency) in **French or Arabic**.
3. **Chat box**: *"Which truck should I inspect first?"*, answered from the fleet data.

## 4. How it works (one line per layer)

- **ML**: LightGBM vs. logistic-regression baseline, threshold tuned for **recall on failures**.
- **Explain**: SHAP gives the top 3 contributing sensors per truck.
- **GenAI (RAG)**: risk score + SHAP drivers + retrieved maintenance docs → LLM → strict JSON work order. No invention outside the provided documents.
- **Chat**: the LLM calls fixed functions (`top_risk`, `get_truck`, `filter_by_urgency`). No generated code is executed.

## 5. Success criteria (what the jury sees)

- [ ] Recall on failures clearly above the baseline (PR-AUC and recall, not accuracy)
- [ ] Every alert comes with a cause and an action a mechanic can follow
- [ ] Demo runs in under 3 minutes, with a cached fallback if the network fails
- [ ] Cost-saving estimate with visible assumptions

## 6. Scope guardrails

**In:** the three deliverables above.
**Out:** real-time telemetry, auth, multi-tenant, mobile app, fleet GPS, model retraining pipeline.

## 7. Honest limits

The dataset (UCI AI4I 2020) simulates **machining-tool sensors**, not trucks. We map the columns to engine/component equivalents and assign rows to a fictional fleet. The goal is to demonstrate the **approach** (predict → explain → act), not production accuracy on real vehicles.

Dataset: UCI AI4I 2020 (synthetic, 10,000 rows). vehicle_id values are synthetic.

## Findings
- Failure rate is about 3.4%, so the dataset is strongly imbalanced.
- Drop UDI and Product ID as identifiers, and drop TWF, HDF, PWF, OSF, and RNF as target leakage.
- Recall on failures is the chosen main metric because it measures detection of the rare failure class.
- Monitor precision and PR-AUC alongside recall to control false alarms and assess ranking performance.
- Accuracy alone is misleading: predicting no failure for every row would be about 96.6% accurate.

Predictions on split='train' rows are in-sample; the honest metrics come from the test split only.

## 8. Pitch in 30 seconds

> Fleet managers lose money to unplanned breakdowns. Our app scores every truck's failure risk, explains the top causes, and hands the mechanic a work order in French or Arabic. Recall on failures goes from X% to Y%, which on a 40-truck fleet saves about Z MAD per year under stated assumptions.
