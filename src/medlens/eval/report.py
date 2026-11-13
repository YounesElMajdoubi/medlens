"""Turns benchmark JSON into a Markdown report (results/RESULTS.md) and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PALETTE = ["#9AA5B1", "#7B8794", "#3E7CB1", "#1F5F99", "#0B3C6E"]

SYSTEM_LABELS = {
    "closed_book": "LLM seul (closed-book)",
    "naive_rag": "RAG naïf (BM25+dense, sans agent)",
    "medlens": "MedLens (agentique, correctif)",
    "oracle": "Oracle (abstract gold fourni)",
}


def _fmt(m: dict[str, float], pct: bool = True) -> str:
    f = 100 if pct else 1
    d = 1 if pct else 3
    return f"{m['mean'] * f:.{d}f} [{m['ci_low'] * f:.{d}f}–{m['ci_high'] * f:.{d}f}]"


def retrieval_table(res: dict[str, Any]) -> str:
    cols = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]
    lines = [
        f"**Retrieval — PubMedQA, n = {res['n_questions']} questions** (moyenne [IC 95 % bootstrap], en %)\n",
        "| Configuration | " + " | ".join(c.upper() if c.startswith("mrr") else c.capitalize() for c in cols) + " | Latence p50 (ms) |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    for name, s in res["configs"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(s[c]) for c in cols if c in s) + f" | {s['latency_ms_p50']:.0f} |")
    return "\n".join(lines)


def qa_table(res: dict[str, Any]) -> str:
    lines = [
        f"**Question-answering — PubMedQA (yes/no/maybe), n = {res['n_questions']}** "
        f"(distribution gold : {res['label_distribution']})\n",
        "| Système | Accuracy % | Macro-F1 % | Evidence recall % | Fidélité (LLM-judge) % | Appels LLM / q | Coût / 1000 q (USD) | Latence p50 (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in res["systems"].items():
        er = _fmt(s["evidence_recall"]) if "evidence_recall" in s else "—"
        fa = _fmt(s["faithfulness_llm_judge"]) if "faithfulness_llm_judge" in s else "—"
        lines.append(
            f"| {SYSTEM_LABELS.get(name, name)} | {_fmt(s['accuracy'])} | {_fmt(s['macro_f1'])} | {er} | {fa} | "
            f"{s['llm_calls_per_question']} | {s['cost_usd_per_question'] * 1000:.2f} | {s['latency_ms_p50'] / 1000:.1f} |"
        )
    if res.get("mcnemar"):
        lines += ["", "**Tests de McNemar exacts (appariés)**", "", "| Comparaison | A juste / B faux | B juste / A faux | p |", "|---|---|---|---|"]
        for k, t in res["mcnemar"].items():
            lines.append(f"| {k} | {t['b']} | {t['c']} | {t['p_value']:.3g} |")
    return "\n".join(lines)


def write_report(out_dir: Path, retrieval: dict[str, Any] | None, qa: dict[str, Any] | None, meta: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = ["# Résultats MedLens", "", "Généré automatiquement par `medlens eval` — ne pas éditer à la main.", "",
             "| Paramètre | Valeur |", "|---|---|"]
    parts += [f"| {k} | `{v}` |" for k, v in meta.items()]
    if retrieval:
        parts += ["", "## Retrieval", "", retrieval_table(retrieval), "", "![retrieval](retrieval.png)"]
    if qa:
        parts += ["", "## Question-answering", "", qa_table(qa), "", "![qa](qa_accuracy.png)"]
    path = out_dir / "RESULTS.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    _charts(out_dir, retrieval, qa)
    return path


def _charts(out_dir: Path, retrieval: dict[str, Any] | None, qa: dict[str, Any] | None) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    if retrieval:
        names = list(retrieval["configs"])
        metrics = ["recall@5", "mrr@10"]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        width = 0.38
        for j, m in enumerate(metrics):
            vals = [retrieval["configs"][n][m]["mean"] * 100 for n in names]
            err = [[(retrieval["configs"][n][m]["mean"] - retrieval["configs"][n][m]["ci_low"]) * 100 for n in names],
                   [(retrieval["configs"][n][m]["ci_high"] - retrieval["configs"][n][m]["mean"]) * 100 for n in names]]
            xs = [i + (j - 0.5) * width for i in range(len(names))]
            ax.bar(xs, vals, width, yerr=err, capsize=3, label=m.upper() if "mrr" in m else "Recall@5",
                   color=("#2F6FB0", "#E07B39")[j])
        ax.set_xticks(range(len(names)), [n.replace(" + ", "\n+ ") for n in names], fontsize=8)
        ax.set_ylabel("%")
        ax.set_ylim(0, 100)
        ax.set_title("Ablation du retrieval (IC 95 %)", pad=26)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        fig.savefig(out_dir / "retrieval.png", dpi=160)
        plt.close(fig)
    if qa:
        names = list(qa["systems"])
        vals = [qa["systems"][n]["accuracy"]["mean"] * 100 for n in names]
        err = [[(qa["systems"][n]["accuracy"]["mean"] - qa["systems"][n]["accuracy"]["ci_low"]) * 100 for n in names],
               [(qa["systems"][n]["accuracy"]["ci_high"] - qa["systems"][n]["accuracy"]["mean"]) * 100 for n in names]]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(range(len(names)), vals, yerr=err, capsize=4, color=PALETTE[: len(names)])
        ax.set_xticks(range(len(names)), [SYSTEM_LABELS.get(n, n).replace(" (", "\n(") for n in names], fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title("PubMedQA — accuracy (IC 95 % bootstrap)")
        for i, v in enumerate(vals):
            ax.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "qa_accuracy.png", dpi=160)
        plt.close(fig)
