# AI & Automated Tooling Disclosure Statement

In accordance with IEEE, Springer Nature, and institutional academic integrity policies regarding automated assistance in software validation and manuscript preparation:

1. **Permitted Roles Used:** Automated tooling and AI-assisted research engineering workflows were used for:
   - Static code-to-claim verification (`SentinelShield-WiFi-Threat-Detection` `paper-artifact` branch);
   - Re-execution and independent verification of offline scikit-learn benchmark scripts (`13_Reproducibility_Package/run_experimental_benchmark.py`);
   - Crossref REST API bibliographic verification (`reference_verification_20.csv`), visualization generation (`fig01`–`fig05`), LaTeX/DOCX/PDF manuscript formatting, and grammatical editing.
2. **Strict Integrity Guardrails Enforced:**
   - **Zero Fabricated Observations:** No synthetic, mocked, or AI-generated rows were injected into `main_60_pair_collection_template.csv` or `clean_wifi_dataset.csv`; pending physical field measurements are marked `Awaiting experimental data`.
   - **Zero Fabricated Citations:** All 20 core references and DOIs were verified directly against Crossref REST responses (`18/19`), local source PDF (`[4]` `journal_jips_16-3_1832757858.pdf`), and official URL (`[18]`).
3. **Human Author Accountability:** The human authors (Om Nawgire, Raj Mhatre, Shubham Mutgekar) and project supervisor review, validate, and assume full scholarly responsibility for all physical experiments, code execution, statistical claims, and final manuscript text prior to submission.
