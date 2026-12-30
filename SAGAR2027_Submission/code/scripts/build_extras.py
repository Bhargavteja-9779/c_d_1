"""Supplementary tables (from result files) and a short cover letter."""
import os

import pandas as pd
from docx import Document

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TAB, RES = os.path.join(ROOT, "tables"), os.path.join(ROOT, "results")


def md(df):
    df = df.round(4)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(object).fillna("").to_numpy().tolist()]
    return "\n".join(rows)


def main():
    sup = os.path.join(ROOT, "supplementary")
    os.makedirs(sup, exist_ok=True)
    sens = pd.read_csv(os.path.join(RES, "sensitivity_2019.csv"))
    bc = pd.read_csv(os.path.join(RES, "bias_correction_2019.csv"))
    parts = ["# Supplementary tables",
             "## S1. Shifted period, January-September 2020", md(pd.read_csv(os.path.join(TAB, "table_main_shift2020.csv"))),
             "## S2. Step-size sensitivity, mean 2019 Winkler score",
             md(sens.groupby(["eta", "method"]).winkler.mean().unstack().reset_index()),
             "## S3. Bias-corrected baselines, 2019",
             md(bc.groupby("method")[["coverage", "winkler", "gap_heldout"]].mean().reset_index()),
             "## S4. FuzzCal per task, 2019", md(pd.read_csv(os.path.join(TAB, "table_pertask_fuzzcal.csv")))]
    open(os.path.join(sup, "supplementary_tables.md"), "w").write("\n\n".join(parts) + "\n")

    letter = Document()
    for p in [
        "To the Programme Committee, SAGAR2027",
        "We submit the manuscript \"Fuzzy-Rule Online Calibration of Prediction Intervals for Load, Wind and Solar "
        "Forecasting: Benefits and Limits under Delayed Feedback\" for consideration.",
        "The paper studies a small Takagi-Sugeno fuzzy layer that turns any point forecast into prediction intervals "
        "and learns online under realistic feedback delay. On 23 European series it improves on standard conformal "
        "calibrators; a linear model of the same inputs performs comparably, and the paper reports this and the "
        "method's weakness after abrupt changes. The work fits the conference theme of soft computing applications "
        "in smart grids and renewable energy.",
        "[Authors to confirm before sending:] The work is original, is not under consideration elsewhere, and all "
        "authors approve the submission. Use of an AI assistant is declared in the manuscript.",
        "Sincerely,\n[Corresponding author name]\n[Affiliation]\n[Email]"]:
        letter.add_paragraph(p)
    os.makedirs(os.path.join(ROOT, "manuscript"), exist_ok=True)
    letter.save(os.path.join(ROOT, "manuscript", "cover_letter.docx"))


if __name__ == "__main__":
    main()
