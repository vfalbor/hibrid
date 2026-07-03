# Referee reports — hibrid evaluation paper

The paper was reviewed by an **independent AI referee agent** (separate session from the authors),
per The PaMaBAI Journal's disclosed-AI-review policy. Three rounds; published verbatim in summary.

## Round 1 — NOT APPROVED (2026-07-03)

**Data consistency: verified.** The referee recomputed every headline number from
`eval_results.json` over the 15 judged rows and confirmed all reproduce exactly (overall
0.631/0.955 = 66.1%; per-axis and per-difficulty tables; parity 4/15; tokens 9,487→8,401 = −11.4%;
routed Q 0.887 = 92.9%). Writing/structure judged strong and honest.

**Blocking defects found:**
1. Figure titles/labels clipped at image boundaries (Figs 2–4): "(n=1" for "(n=15)", "brid keeps"
   for "hibrid keeps", "not compara" for "not comparable". Decisive defect.
2. Fig 3 data label printed an un-rounded float `q=0.9546666666666667`.
3. **Workload split misstated**: text said "8 trivial / 8 hard" but the raw data is
   **9 trivial / 7 hard** (also internally inconsistent with the judged 8/7 after one drop).
4. (Minor) Reconcile the raw file's top-level summary (9,645 tokens / 2.6%, live 16-row engine run)
   with the paper's judged-15 policy numbers (9,487 / 11.4%).
5. (Minor) Verify FrugalGPT's venue.

**Authors' response:** figures regenerated with tight bounding boxes; label rounded; split corrected
to 9/7 (verified against raw data); reconciliation footnote added in RQ2; FrugalGPT confirmed
published in TMLR via its arXiv abstract page.

## Round 2 — NOT APPROVED (2026-07-03)

Four of five items confirmed fixed on the recompiled PDF. One remaining blocker: Figure 4's x-axis
label still clipped ("...not compara"), because the long label overflowed the canvas on the right.

**Authors' response:** axis label shortened to "reported cost / token saving (%)"; the
"authors' own conditions; not comparable" qualifier retained in the caption and body text.

## Round 3 — APPROVED (2026-07-03)

> "The last blocker is fixed: Figure 4's x-axis label now reads in full with no truncation
> (confirmed on the rendered PDF page 6). **VERDICT: APPROVED.** Data integrity: every headline
> number recomputed from eval_results.json matches exactly. Presentation: all four figures render
> cleanly; booktabs tables, author-year citations, references, page numbers all professional.
> Structure and writing: complete and correctly ordered; honest framing with no overclaiming.
> This now reads and looks like a submission-grade TMLR-style paper."

---
*Why publish this: the journal's editorial policy is AI peer review, disclosed. A rejection that
caught a real data error (the 8/8 vs 9/7 split) is evidence the review is real, not theatre.*
