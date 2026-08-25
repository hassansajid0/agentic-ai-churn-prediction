# Literature Review Outline (Week 1-2)

**Purpose:** Structured outline for the literature review, aligned with the project specification.

---

## 1. Introduction to the review

- Telecom churn as a strategic and financial problem  
- Cost of acquisition vs retention (Gallo, 2014)  
- From prediction scores → explainable → **actionable** systems (gap statement)

---

## 2. Machine learning for telecom churn prediction

### 2.1 Classical and statistical approaches
- Logistic regression, survival analysis: interpretable but limited non-linearity.  
- Ahmad, Jafar & Aljoumaa (2019): ML on big data platforms for telecom churn  

### 2.2 Ensemble and modern tabular methods
- Random Forest, XGBoost dominance on benchmark datasets  
- Manzoor, Qureshi & Hameed (2024) review of ML methods for churn  
- CatBoost and categorical-feature handling (Prokhorenkova et al., 2018)  

### 2.3 Class imbalance
- Typical churn rates ~15-30%  
- SMOTE / cost-sensitive learning trade-offs  

### 2.4 Deep learning note (boundary)
- Sequence models for usage data (Imani, 2025): accuracy vs interpretability trade-off  
- Out of core scope for this project’s tabular Telco dataset focus  

---

## 3. Explainable AI for churn decisions

- Business need for auditable, stakeholder-friendly explanations  
- SHAP and LIME for global/local attribution  
- Shaikhsurab, Alshammari & Alshammari (2024): feature selection + ensemble + XAI themes  
- Gap: explanation charts still require a human to decide the **next action**  

---

## 4. Agentic and generative AI architectures

### 4.1 Reasoning-and-acting agents
- ReAct (Yao et al., 2022)  

### 4.2 Multi-agent orchestration
- AutoGen (Wu et al., 2023)  
- Google Agent Development Kit: ADK (Google, 2026) for tool-using, composable agents  

### 4.3 Positioning of this project
- Churn literature: prediction (+ sometimes XAI)  
- Agent literature: customer service / automation  
- **Intersection underexplored:** ML churn model + SHAP + LLM agents that explain **and** draft retention actions  

---

## 5. Evaluation of agents and responsible AI (boundaries)

Acknowledged as context / future work, not full implementation:

- AgentBench (Liu et al., 2023); HELM (Liang et al., 2022)  
- Fairness: Barocas & Selbst (2016); Buolamwini & Gebru (2018)  
- LLM guardrails: Guardrails AI (2024); NVIDIA NeMo Guardrails (2024)  

---

## 6. Synthesis and research gap

| What exists | What is missing | This project’s contribution |
|-------------|-----------------|-----------------------------|
| Strong churn classifiers | Action after the score | Prediction Agent + SHAP |
| XAI charts for analysts | Non-technical plain English | Communication Agent |
| Multi-agent frameworks | Telecom churn case study with ADK | Orchestrator + Streamlit demo |

**Research framing:** Design, build, and evaluate a compact agentic system that closes the gap between accurate-but-silent models and actionable retention support.

---

## 7. Working reference list (from approved specification)

Full bibliographic details are in the project specification; key anchors:

- Ahmad et al. (2019): *Journal of Big Data*  
- Gallo (2014): HBR  
- Google (2026): ADK documentation  
- Imani (2025): literature review preprints  
- Manzoor et al. (2024): review of ML churn methods  
- Prokhorenkova et al. (2018): CatBoost  
- Shaikhsurab et al. (2024): arXiv churn + ensemble  
- Wirth & Hipp (2000): CRISP-DM  
- Wu et al. (2023): AutoGen  
- Yao et al. (2022): ReAct  

---

## 8. Progress note for supervisor

- Specification literature section already drafted and approved with proposal  
- This outline organises expansion for the final dissertation (target depth: full Literature Review chapter)  
- Next literature activity: deepen ADK / agent evaluation citations during agent implementation weeks  
