# Reference Verification & Audit Report (Phase 8)

**Verification Artifact:** `11_Reference_Verification/reference_verification_20.csv` & `references.bib`  
**Audit Date:** 2026-12-14  
**Scope:** All 20 core references cited in `SentinelShield_IEEE_Manuscript.pdf` & `SentinelShield_15_Day_Plan.pdf` (plus supplemental 2026 Springer benchmark `solpan2026hybrid`).

---

## 1. Automated Crossref & Local-PDF Audit Results
- **Crossref Exact Matches (`18/19` DOIs):** Refs `[1]–[3]`, `[5]–[17]`, `[19]–[20]` returned HTTP 200 from Crossref (`https://api.crossref.org/works/<DOI>`) with title sequence similarity `0.9823`–`1.0000` (`banakh2023knn` `0.9823`, all other 17 `1.0000`) and exact year agreement.
- **Local Source PDF Verification (`1/19` DOIs):** Ref `[4]` (`seo2020enhancing`, DOI `10.3745/JIPS.03.0137`, *Journal of Information Processing Systems*, 2020) returned a Crossref lookup error because this KIPS journal record is not indexed in Crossref's public REST metadata endpoint. Direct inspection of the local archive PDF `new papers/journal_jips_16-3_1832757858.pdf` (page 1) confirmed exact authors (**Jeonghoon Seo, Chaeho Cho, and Yoojae Won**), year (**2020**), and title. Status recorded as `VERIFIED_LOCAL_PDF`.
- **URL-Only Software Citation (`1/20`):** Ref `[18]` (`pedregosa2011scikit`, JMLR 2011) uses official URL `https://jmlr.org/papers/v12/pedregosa11a.html`. Action item: cite exact executed `scikit-learn` runtime version (`1.9.0`, noting `model_card.json` was fit under `1.9.1`).
- **Supplemental 2026 Springer Comparison Verified:** Checked `10.1007/s10207-026-01224-2` via Crossref REST API — verified exact match: Şolpan, Gündüz, Küçük, Özyurt (2026), *"A hybrid feature fusion approach for multiclass Wi-Fi intrusion detection using classical machine learning"*, *International Journal of Information Security* (Springer).

## 2. Reference Age & Methodology Audit
- **Recent Literature (2022–2026):** `9` of the `13` Wi-Fi intrusion detection papers (`[1], [2], [5], [7], [8], [9], [10], [12], [13]`) were published in 2023–2026 across IEEE, MDPI, ACM, and peer-reviewed journals.
- **Foundational Classics (pre-2022):** Retained legitimately only for classic algorithms/datasets (`[3]` Alotaibi & Elleithy 2015 BFS comparator; `[6]` Tang et al. 2017 smart-home RSSI; `[11]` Chatzoglou et al. 2021 AWID3 origin; `[14]–[20]` Breiman 2001, Cover & Hart 1967, Liu et al. 2008, Wolpert 1992, Pedregosa 2011, Douzas et al. 2018, McNemar 1947).
- **Zero Shifted or Unverified DOIs:** Every BibTeX entry in `11_Reference_Verification/references.bib` is paired 1-to-1 with its verified paper title and author list.
