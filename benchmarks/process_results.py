"""Aggregate cumulative checkpoints and write CSV and LaTeX paper tables."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

from core_estimation.storage import DATA, write_csv


GROUP_FIELDS = ("suite", "game", "players", "scheme", "checkpoint", "budget_type",
                "volume_method", "probe_count", "burn_in", "batch", "cap", "alpha", "delta",
                "adaptive_protocol")
METRICS = ("draws", "distinct", "recovered", "epr", "vr", "vr_lower", "vr_upper", "rdc",
           "hausdorff", "hausdorff_lower", "hausdorff_upper", "max_gap", "validation_draws",
           "training_draws", "validation_per_stage", "effective_cap",
           "required_validation_batch", "lp_solves",
           "build_seconds", "load_seconds", "step1_seconds", "solve_seconds", "step2_seconds",
           "probe_setup_seconds", "evaluation_seconds", "total_seconds", "generation_seconds",
           "stopping_seconds")
GAME_NAMES = {"savings": "Savings", "nonconvex": "Non-convex", "museum": "Museum",
              "bankruptcy": "Bankruptcy", "assignment": "Assignment"}
PHASES = (("build_seconds", "LP build"), ("step1_seconds", "Step 1"),
          ("step2_seconds", "Step 2"))


def _read_rows(paths):
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            required = {"suite", "game", "players", "scheme", "replicate", "seed", "draws"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} does not contain raw experiment rows.")
            yield from reader


def summarize(paths):
    """Compute means and sample SDs across the independent replicate rows."""
    groups = defaultdict(list)
    replicate_keys = set()
    for row in _read_rows(paths):
        suite = row["suite"]
        if suite == "adaptive":
            if row.get("adaptive_protocol") != "paper_section_3_4":
                raise ValueError("Legacy adaptive rows use a different stopping protocol. "
                                 "Rerun Table 7 with the Section 3.4 implementation.")
            training, validation, draws, solves = (int(row[key]) for key in (
                "training_draws", "validation_draws", "draws", "lp_solves"))
            batch, cap = int(row["batch"]), int(row["cap"])
            effective_cap = int(row["effective_cap"])
            if not (training == batch and validation >= batch and validation % batch == 0
                    and draws == training + validation and effective_cap == (cap // batch) * batch
                    and draws <= effective_cap and solves == training + 2 * validation):
                raise ValueError("Inconsistent adaptive direction counts in the raw CSV.")
        key_field = {"models": "draws", "comparison": "budget", "adaptive": "epsilon"}[suite]
        row["checkpoint"] = row[key_field] or "0"
        keys = tuple(row.get(name, "") or "" for name in GROUP_FIELDS)
        unique = (*keys, row["seed"], row["replicate"])
        if unique in replicate_keys:
            raise ValueError(f"Duplicate replicate at {keys} (seed {row['seed']}, run {row['replicate']}).")
        replicate_keys.add(unique)
        groups[keys].append(row)
    if not groups:
        raise ValueError("The supplied files contain no runs.")
    summaries = []
    for keys, group in groups.items():
        row = dict(zip(GROUP_FIELDS, keys))
        reference = {v["reference_vertices"] for v in group if v.get("reference_vertices")}
        if len(reference) > 1:
            raise ValueError(f"Conflicting reference sizes at {keys}.")
        statuses = sorted({v["volume_status"] for v in group if v.get("volume_status")})
        row.update(
            runs=len(group), reference_vertices=next(iter(reference), None),
            volume_complete=sum(v.get("volume_status") == "complete" for v in group),
            volume_status="; ".join(statuses),
            accepted=sum(v.get("accepted") == "True" for v in group) if row["suite"] == "adaptive" else None,
            confidence_target_met=sum(v.get("confidence_target_met") == "True" for v in group)
            if row["suite"] == "adaptive" else None,
        )
        for metric in METRICS:
            values = [float(v[metric]) for v in group if v.get(metric)]
            if any(not isfinite(value) for value in values):
                raise ValueError(f"Nonfinite {metric} at {keys}.")
            row[metric + "_n"] = len(values)
            row[metric + "_mean"] = fmean(values) if values else None
            row[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(row)
    return sorted(summaries, key=lambda r: (
        r["suite"], list(GAME_NAMES).index(r["game"]), int(r["players"]),
        r["scheme"], float(r["checkpoint"]), r["volume_method"],
    ))


def _estimate(row, key, decimals=2, scale=1, brackets=False):
    mean, sd = row[key + "_mean"], row[key + "_sd"]
    if mean is None:
        return "--"
    if brackets:
        lower, upper = row[key + "_lower_mean"], row[key + "_upper_mean"]
        if lower is not None and (upper - lower) * scale >= 0.005:
            return rf"$[{lower * scale:.{decimals}f},{upper * scale:.{decimals}f}]$"
    cell = f"{mean * scale:.{decimals}f}"
    if sd is not None:
        cell += rf"\pm{sd * scale:.{decimals}f}"
    return "$" + cell + "$"


def _tabular(headings, rows, header=(), columns=None):
    columns = columns or "ll" + "r" * (len(headings) - 2)
    return [
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header,
        " & ".join(headings) + r" \\", r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}",
    ]


def _table(caption, label, headings, rows, *, header=(), columns=None,
           resize=True, tabcolsep=3):
    body = _tabular(headings, rows, header, columns)
    if resize:
        body = [r"\resizebox{\linewidth}{!}{%", *body, "}"]
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering\footnotesize",
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}pt}}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        *body, r"\end{table}",
    ])


def _model_tables(summaries, quality_only):
    for number, (game, title) in enumerate(GAME_NAMES.items(), start=1):
        group = [r for r in summaries if r["game"] == game and r["suite"] == "models"]
        if not group:
            continue
        phases = [phase for phase in PHASES if not quality_only and
                  any(row[phase[0] + "_n"] for row in group)]
        headings = [r"$n$ (\#vertices)", "Scheme", "$k$",
                    "EPR", "VR", "RDC", "Hausdorff"]
        headings.extend(title for _, title in phases)

        groups = r" & & & \multicolumn{4}{c}{Approximation quality (\%)}"
        rules = r"\cmidrule(lr){4-7}"
        if phases:
            groups += rf" & \multicolumn{{{len(phases)}}}{{c}}{{Phase time (s)}}"
            rules += rf"\cmidrule(lr){{8-{7 + len(phases)}}}"
        header = (groups + r" \\", rules)
        rows = []
        for row in group:
            cell = "$" + row["checkpoint"] + (
                r"^{\dagger}$" if row["volume_method"] == "probe" else "$"
            )
            rows.append([
                f"{row['players']} ({int(row['reference_vertices']):,})", row["scheme"], cell,
                _estimate(row, "epr", scale=100), _estimate(row, "vr", decimals=3, scale=100, brackets=True),
                _estimate(row, "rdc", decimals=3, scale=100),
                _estimate(row, "hausdorff", scale=100, brackets=True),
                *(_estimate(row, key, decimals=6 if key == "build_seconds" else 5)
                  for key, _ in phases),
            ])
        caption = f"Model {number}. {title}. Means and sample standard deviations across independent runs."
        if any(r["volume_method"] == "probe" for r in group):
            caption += r" A dagger marks VR estimated from independent uniform core probes."
        label = "tab:assignment-simulations" if game == "assignment" else f"Table {number}"
        yield _table(caption, label, headings, rows, header=header,
                     columns="lc" + "r" * (len(headings) - 2))


def _comparison_tables(summaries):
    budgets = (2, 5, 10)
    methods = ("D", "R", "HR")
    records = {}

    for row in summaries:
        if row["suite"] != "comparison" or row["budget_type"] != "seconds":
            continue
        target = float(row["checkpoint"])
        method = row["scheme"]
        if target not in budgets or method not in methods:
            continue
        key = (row["game"], row["players"], method, target)
        if key in records:
            raise ValueError(f"Multiple comparison settings for {key}")
        records[key] = row

    if not records:
        return

    def cells(game, players, method, target):
        row = records.get((game, players, method, target))
        if row is None:
            return ["--", "--"]
        vr = row["vr_mean"]
        if vr is None and row["hausdorff_mean"] is None:
            status = row["volume_status"].lower()
            if "memory" in status:
                return [r"\multicolumn{2}{c}{Memory limit}"]
            if status == "time limit":
                return [r"\multicolumn{2}{c}{Time limit}"]
        decimals = 2
        if vr is not None and 0 < vr < 0.001:
            decimals = 4 if vr < 0.0001 else 3
        if vr is not None and 0.9998 <= vr < 1.0:
            decimals = 3
        return [
            _estimate(row, "vr", decimals=decimals, scale=100, brackets=True),
            _estimate(row, "hausdorff", scale=100, brackets=True),
        ]

    games = sorted({key[:2] for key in records},
                   key=lambda key: (list(GAME_NAMES).index(key[0]), int(key[1])))
    metrics = [r"VR (\%)", r"Hausdorff (\%)"]
    common_rows = []

    for game, players in games:
        name = f"{GAME_NAMES[game]} ({players})"
        for index, method in enumerate(methods):
            values = [name if index == 0 else "", r"H\&R" if method == "HR" else method]
            for target in budgets:
                values.extend(cells(game, players, method, target))
            common_rows.append(values)

    header = (
        r" & & \multicolumn{2}{c}{2 s target} & \multicolumn{2}{c}{5 s target} & \multicolumn{2}{c}{10 s target} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
    )
    yield _table(
        "Comparison at common wall-clock targets. Entries report means and sample "
        "standard deviations where repeated.",
        "tab: wall-volume", ["Game ($n$)", "Scheme"] + metrics * 3, common_rows,
        header=header, columns="@{}llrrrrrr@{}", resize=False,
    )


def _diagnostic_tables(summaries, quality_only):
    adaptive = [row for row in summaries if row["suite"] == "adaptive"
                and float(row["checkpoint"]) in (0.10, 0.05, 0.01)]
    if adaptive:
        headings = ["Game", "Scheme", r"$\varepsilon$", "$k$", "$G_k$",
                    r"EPR (\%)", r"VR (\%)", r"RDC (\%)"]
        if not quality_only:
            headings.append("Time (s)")
        rows = []
        order = lambda r: (list(GAME_NAMES).index(r["game"]), int(r["players"]),
                           r["scheme"], -float(r["checkpoint"]))
        for row in sorted(adaptive, key=order):
            gap = row["max_gap_mean"]
            cells = [
                f"{GAME_NAMES[row['game']]} ({row['players']})", row["scheme"],
                rf"${float(row['checkpoint']):.2f}$", _estimate(row, "draws", decimals=1),
                "--" if gap is None else rf"${gap:.4f}$",
                _estimate(row, "epr", scale=100), _estimate(row, "vr", scale=100),
                _estimate(row, "rdc", scale=100),
            ]
            if not quality_only:
                cells.append(_estimate(row, "stopping_seconds", decimals=3))
            rows.append(cells)
        yield _table("Adaptive stopping. Means and sample standard deviations across runs. "
                     r"The count $k$ includes the initial and all validation directions, including the final batch. "
                     "Each validation direction requires two LP solves.",
                     "tab: adaptive_stopping", headings, rows, tabcolsep=4)


def export_latex(summaries, *, quality_only=False):
    tables = [*_model_tables(summaries, quality_only), *_comparison_tables(summaries),
              *_diagnostic_tables(summaries, quality_only)]
    return "% Requires booktabs and graphicx.\n\n" + "\n\n".join(tables) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=DATA / "summary.csv")
    parser.add_argument("--latex", type=Path, default=DATA / "tables.tex")
    parser.add_argument("--quality-only", action="store_true", help="Omit timing columns from LaTeX")
    args = parser.parse_args()
    try:
        summary = summarize(args.inputs)
        for path in (args.output, args.latex):
            if path.exists():
                raise FileExistsError(f"Choose a new output path. {path} already exists.")
        rendered = export_latex(summary, quality_only=args.quality_only)
        write_csv(args.output, summary)
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        with args.latex.open("x", encoding="utf-8") as output:
            output.write(rendered)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
