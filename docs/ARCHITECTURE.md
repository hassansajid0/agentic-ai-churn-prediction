# System Architecture Design

**Project:** Agentic AI for Telecom Customer Churn Prediction & Personalised Retention  
**Status:** Design complete (Week 1-2) · Implementation: dashboard shell + mock agents ready; ML/ADK next  

---

## 1. Design goals

| Goal | Target (from specification) |
|------|-----------------------------|
| Predictive performance | F1 ≥ 0.80 on held-out test set; also report recall, ROC-AUC, MCC |
| Explainability | SHAP global + local (per-customer) attributions |
| Generative quality | Rubric ≥ 4/5 average on ≥ 20 sample outputs (clarity, relevance, tone, grounding) |
| Usability | Lightweight web dashboard (Streamlit) |
| Latency | &lt; 3 seconds end-to-end per customer lookup |
| Scope | Compact 3-agent system (not over-engineered multi-agent swarm) |

---

## 2. High-level architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                              │
│   Customer select  →  Risk score  →  Explanation  →  Retention offer    │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ structured JSON response
┌───────────────────────────────┴─────────────────────────────────────────┐
│                     Orchestrator Agent (Google ADK)                     │
│  • Sequences Prediction → Communication                                 │
│  • Handles errors (missing data, low confidence)                        │
│  • Assembles final payload for UI                                       │
└───────────────┬─────────────────────────────┬───────────────────────────┘
                │                             │
                ▼                             ▼
┌───────────────────────────┐   ┌─────────────────────────────────────────┐
│   Prediction Agent        │   │   Communication Agent                   │
│   • Load model + pipeline │   │   • LLM (prompt-engineered)             │
│   • Predict P(churn)      │   │   • Grounded on SHAP + profile          │
│   • Compute SHAP values   │   │   • Plain-English rationale             │
│   • Return top drivers    │   │   • Personalised retention message      │
└─────────────▲─────────────┘   └─────────────────────────────────────────┘
              │
              │ joblib artefacts
              │
┌─────────────┴───────────────────────────────────────────────────────────┐
│  ML Training Layer (CRISP-DM)                                           │
│  Raw CSV → Clean → ColumnTransformer → SMOTE(train) → 5 classifiers     │
│  → Select best → SHAP explainer → serialise                             │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Agent contracts

### 3.1 Prediction Agent

| Field | Definition |
|-------|------------|
| **Input** | `customer_id` or feature vector for one customer |
| **Tools** | Trained classifier + preprocessing pipeline; SHAP explainer |
| **Output** | `churn_probability` (float 0-1), `risk_band` (Low/Medium/High), `top_drivers[]` with feature name + SHAP value + direction |
| **Errors** | Unknown ID; missing required features; model load failure |

### 3.2 Communication Agent

| Field | Definition |
|-------|------------|
| **Input** | Prediction Agent output + key customer attributes (contract, tenure, segment) |
| **Tool** | Hosted LLM via single grounded prompt |
| **Output** | `explanation` (plain English), `retention_offer` (short actionable message) |
| **Constraints** | Must reference only supplied SHAP drivers and attributes (anti-hallucination) |

### 3.3 Orchestrator Agent

| Field | Definition |
|-------|------------|
| **Input** | Dashboard lookup request |
| **Logic** | Call Prediction → pass result to Communication → merge |
| **Output** | Single structured response for UI |
| **Edge cases** | No data / very low probability / API timeout → graceful message |

---

## 4. Data flow (CRISP-DM + agentic extension)

1. **Business understanding**: reduce costly churn with actionable, explainable support  
2. **Data understanding**: Telco Customer Churn (7,043 × 21); EDA completed (see `reports/EDA_SUMMARY.md`)  
3. **Data preparation**: encode, scale, stratified split 70/15/15; SMOTE on train only  
4. **Modelling**: LR, RF, XGBoost, SVM-RBF, CatBoost; CV + hyperparameter search  
5. **Evaluation**: quantitative metrics + generative rubric + latency  
6. **Deployment (demo)**: Streamlit + serialised model + ADK agents (local/controlled demo)

---

## 5. Technology stack

| Layer | Technology | Status |
|-------|------------|--------|
| Language | Python 3.10+ | ✅ |
| Data | pandas, numpy | ✅ |
| ML | scikit-learn, XGBoost, CatBoost, imbalanced-learn | ⏳ next |
| XAI | SHAP | ⏳ next |
| Agents | Google ADK | ⏳ planned |
| LLM | Hosted API (prompt-grounded) | ⏳ planned |
| UI | Streamlit | ✅ shell |
| Persistence | joblib model artefacts | ⏳ planned |

---

## 6. Risk bands (dashboard convention)

| Probability | Band |
|-------------|------|
| ≥ 0.70 | High |
| 0.40 - 0.69 | Medium |
| &lt; 0.40 | Low |

*(Thresholds are operational defaults for the demo; may be calibrated after model selection.)*

---

## 7. Security, ethics & practical bounds

- Secondary, anonymised public dataset only; no live PII  
- Dashboard runs locally / controlled demo; no production CRM write-back  
- Generative text reviewed for quality/safety before report inclusion  
- Explicit scope exclusions (per spec): multi-language offers, real-time feeds, full fairness audit tooling  

---

## 8. Implementation phases (mapped to Gantt)

| Phase | Weeks | Deliverable |
|-------|-------|-------------|
| Setup + EDA + architecture + UI shell | 1-2 | **This package** |
| Preprocessing + model bake-off + SHAP | 3-7 | Best model artefact |
| ADK agents + prompt engineering | 5-9 | Live agent pipeline |
| Dashboard integration | 8-10 | End-to-end UI |
| Testing + evaluation | 10-12 | Metrics + rubric scores |
| Write-up | 12-15 | Dissertation |

---

## 9. Current demo behaviour

Until the trained model and Google ADK are integrated, the dashboard uses `src/agents/mock_pipeline.py` to:

1. Compute a **transparent heuristic** risk score from known high-signal features  
2. Emit **mock SHAP-like drivers**  
3. Produce **templated explanation + retention offer** grounded in those drivers  
4. Log all three agent steps for viva/demo clarity  

This keeps the UI and architecture honest while unblocking screenshots and supervisor walkthroughs.
