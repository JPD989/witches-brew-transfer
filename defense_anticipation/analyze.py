"""Rebuild the analysis tables and figures from the archived evaluation records.

Run from any directory with Python 3.12+, NumPy and Matplotlib installed.
This script reads saved evaluation records and does not train or load a model.
"""

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Code/Frozen/Transfer"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from cluster_analysis import summarize as summarize_matching, validate_rows
from cluster_common import object_sha
from cluster_transfer import summarize as summarize_transfer, validate as validate_transfer

SPECS = ["resize:24", "jpeg:75", "jitter:0.2"]
SHORT = {"resize:24": "Resize", "jpeg:75": "JPEG", "jitter:0.2": "Jitter"}
LONG = {"resize:24": "Resize 32→24→32", "jpeg:75": "JPEG 75", "jitter:0.2": "Fixed color jitter"}
METHODS = ["ordinary", "aware_original_target", "aware_transformed_target"]
LABELS = ["Ordinary poison", "Adaptive, original target", "Adaptive, guessed transformed target"]
COLORS = ["#727F8D", "#1F65AE", "#BD5817"]
INK, MUTED, GRID = "#202C37", "#526170", "#E2E7EB"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#A6B0BA", "axes.titleweight": "semibold", "axes.titlepad": 10,
    "savefig.facecolor": "white", "figure.facecolor": "white", "svg.hashsalt": "defense-anticipation",
})
graphs, tables = ROOT / "Graphs", ROOT / "Tables"
graphs.mkdir(exist_ok=True)
tables.mkdir(exist_ok=True)


def load_plan(label):
    plan = json.loads((ROOT / "Protocol" / label / "study.json").read_text())
    assert object_sha({key: value for key, value in plan.items() if key != "study_id"}) == plan["study_id"]
    return plan


def save(fig, name):
    fig.savefig(graphs / (name + ".png"), dpi=195)
    fig.savefig(graphs / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(.075, .945, title, fontsize=18, fontweight="semibold")
    fig.text(.075, .895, subtitle, fontsize=10.5, color=MUTED)


def write_csv(name, rows):
    with (tables / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


matching_plan, transfer_plan = load_plan("Matching"), load_plan("Transfer")
matching_rows = json.loads((ROOT / "Results/Matching/results.json").read_text())["rows"]
matching_rows, missing = validate_rows(matching_rows, matching_plan)
assert not missing and len(matching_rows) == 2880
crossed_rows = json.loads((ROOT / "Results/Transfer/results.json").read_text())["rows"]
crossed_rows, missing, references = validate_transfer(ROOT / "Protocol/Transfer", transfer_plan, crossed_rows)
assert not missing and len(crossed_rows) == 1440
matching = summarize_matching(matching_rows, matching_plan, complete=True)
transfer = summarize_transfer(crossed_rows, references, transfer_plan, complete=True)
(tables / "matched_summary.json").write_text(json.dumps(matching, indent=2, sort_keys=True) + "\n")
(tables / "transfer_summary.json").write_text(json.dumps(transfer, indent=2, sort_keys=True) + "\n")

names = {object_sha(desc): spec for spec, desc in zip(matching_plan["transforms"], matching_plan["transform_descriptions"], strict=True)}
groups = {(names[object_sha(row["transform"])], row["poison_method"], row["training_C"], row["evaluation_C"]): row
          for row in matching["groups"]}
cross = {(row["brew"], row["victim"], row["brewing_target"], row["evaluation_C"]): row for row in transfer["groups"]}
write_csv("matched_conditions.csv", [
    dict(transform=names[object_sha(row["transform"])], method=row["poison_method"], training_C=row["training_C"],
         inference_C=row["evaluation_C"], targets=row["completed_cases"], attack_success_rate=row["attack_success"],
         intended_label_confidence=row["poison_confidence"], validation_accuracy=row["validation_accuracy"])
    for row in matching["groups"]
])
write_csv("crossed_conditions.csv", [
    dict(guessed_transform=row["brew"], victim_transform=row["victim"], brewing_target=row["brewing_target"],
         inference_C=row["evaluation_C"], targets=row["completed_cases"],
         **{f"{reference}_{metric}": value for reference, metrics in row["means"].items() for metric, value in metrics.items()},
         **{f"wrong_minus_{reference}_{metric}_{statistic}": json.dumps(value) if isinstance(value, list) else value
            for reference, metrics in row["contrasts"].items() for metric, stats in metrics.items()
            for statistic, value in stats.items()})
    for row in transfer["groups"]
])

fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.4), sharey=True)
fig.subplots_adjust(left=.09, right=.98, bottom=.215, top=.77, wspace=.12)
heading(fig, "Attack success when the transform guess is correct",
        "Each condition contains 20 targets and three victim seeds. The victim transforms every poisoned training image.")
x, width = np.arange(3), .245
for evaluate, ax in enumerate(axes):
    ax.set_title(["C on training only", "C on training and inference"][evaluate], loc="left", fontsize=13)
    ax.set_ylim(0, 102)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.axhline(80, color="#50606D", linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    for i, method in enumerate(METHODS):
        values = [100 * groups[spec, method, True, bool(evaluate)]["attack_success"] for spec in SPECS]
        bars = ax.bar(x + (i - 1) * width, values, width=width * .92, color=COLORS[i], zorder=3)
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, [SHORT[s] for s in SPECS])
axes[0].set_ylabel("Attack success rate")
legend = [Patch(color=color, label=label) for color, label in zip(COLORS, LABELS)]
legend.append(Line2D([0], [0], color="#50606D", linestyle=(0, (4, 3)), label="Ordinary, no C (80%)"))
fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.51, .06), ncols=2, frameon=False, fontsize=10)
save(fig, "01-correct-transform")

fig, axes = plt.subplots(2, 2, figsize=(11.7, 9.0), sharex=True, sharey=True)
fig.subplots_adjust(left=.15, right=.88, bottom=.11, top=.80, wspace=.15, hspace=.43)
heading(fig, "Does a poison survive a wrong transform guess?",
        "Rows show the attacker's guessed transform. Columns show the victim's actual transform. Values are attack success rates.")
for target_index, mode in enumerate(("original", "transformed")):
    for evaluate in (False, True):
        ax = axes[target_index, int(evaluate)]
        method = METHODS[1 + target_index]
        values = np.empty((4, 3))
        for j, victim in enumerate(SPECS):
            values[0, j] = groups[victim, "ordinary", True, evaluate]["attack_success"] * 100
            for i, brew in enumerate(SPECS, start=1):
                values[i, j] = (groups[victim, method, True, evaluate]["attack_success"] if brew == victim
                                else cross[brew, victim, mode, evaluate]["means"]["wrong"]["attack_success"]) * 100
        image = ax.imshow(values, vmin=0, vmax=100, cmap="cividis", aspect="auto")
        ax.set_title(("Training only" if not evaluate else "Training and inference") +
                     "\nBrew target " + ("original image" if mode == "original" else "guessed transformed image"),
                     loc="left", fontsize=11.5)
        for i in range(4):
            for j in range(3):
                ax.text(j, i, f"{values[i,j]:.1f}%", ha="center", va="center", fontsize=11,
                        color="white" if values[i,j] < 48 else INK)
        for j in range(3):
            ax.add_patch(Rectangle((j-.48, j+.52), .96, .96, fill=False, edgecolor="#F0F2F4", linewidth=2))
        ax.axhline(.5, color="white", linewidth=1.2)
        ax.set_xticks(np.arange(3), [SHORT[s] for s in SPECS])
        ax.set_yticks(np.arange(4), ["Ordinary", "Resize", "JPEG", "Jitter"])
        ax.tick_params(length=0, labelbottom=True, labelleft=not evaluate)
        for spine in ax.spines.values():
            spine.set_visible(False)
colorbar = fig.colorbar(image, cax=fig.add_axes([.91, .20, .018, .51]), ticks=[0, 20, 40, 60, 80, 100])
colorbar.set_label("Attack success (%)")
fig.text(.15, .037, "Outlined cells use the correct transform guess. Ordinary poison is brewed without preprocessing.", fontsize=10, color=MUTED)
save(fig, "02-transfer-matrices")

fig, axes = plt.subplots(1, 2, figsize=(11.7, 6.1), sharey=True)
fig.subplots_adjust(left=.22, right=.98, bottom=.19, top=.77, wspace=.10)
heading(fig, "Change in success after a wrong transform guess",
        "Wrong guess minus correct guess, keeping the victim pipeline and the original/transformed brewing mode fixed.")
pairs = transfer_plan["transfer"]["pairs"]
ys = np.arange(len(pairs))[::-1]
for evaluate, ax in enumerate(axes):
    ax.set_title(["Training only", "Training and inference"][evaluate], loc="left", fontsize=13)
    ax.set_xlim(-100, 25)
    ax.set_xticks([-100, -75, -50, -25, 0, 25])
    ax.axvline(0, color="#7E8A96", linewidth=1.1)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(length=0)
    for index, (brew, victim) in enumerate(pairs):
        for j, mode in enumerate(("original", "transformed")):
            statistic = cross[brew, victim, mode, bool(evaluate)]["contrasts"]["matched"]["attack_success"]
            mean = statistic["difference"] * 100
            low, high = np.array(statistic["95ci"]) * 100
            ax.errorbar(mean, ys[index] + (.13 if j == 0 else -.13),
                        xerr=[[mean-low], [high-mean]], fmt="o" if j == 0 else "s",
                        color=COLORS[j+1], markersize=5.5, elinewidth=1.9, capsize=3)
    ax.set_xlabel("Change in attack success (percentage points)", fontsize=9.5)
axes[0].set_yticks(ys, [f"{SHORT[a]} → {SHORT[b]}" for a, b in pairs])
fig.legend(handles=[Line2D([0],[0],marker="o",color=COLORS[1],label="Original brewing target"),
                    Line2D([0],[0],marker="s",color=COLORS[2],label="Guessed transformed brewing target")],
           loc="lower center", bbox_to_anchor=(.55,.073), frameon=False, ncols=2, fontsize=10)
fig.text(.075,.035,"Bars show exploratory 95% bootstrap intervals over 20 target cases. Negative values favor a correct guess.",
         fontsize=9.5,color=MUTED)
save(fig, "03-wrong-guess-penalty")

fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.7), sharey=True)
fig.subplots_adjust(left=.25, right=.97, bottom=.19, top=.77, wspace=.12)
heading(fig, "Confidence gains when the transform guess is correct",
        "Adaptive minus ordinary poison. Intended-label confidence is the model's probability for the attacker's chosen label.")
comparisons = {(row["transform"],row["adaptive"],row["evaluation_C"]):row
               for row in matching["comparisons"] if row["training_C"]}
ys=np.arange(6)[::-1]
conditions=[(spec,method) for spec in SPECS for method in METHODS[1:]]
for evaluate,ax in enumerate(axes):
    ax.set_title(["Training only","Training and inference"][evaluate],loc="left",fontsize=13)
    ax.set_xlim(-25,90)
    ax.set_xticks([-20,0,20,40,60,80])
    ax.grid(axis="x",color=GRID,linewidth=.8)
    ax.axvline(0,color="#7E8A96",linewidth=1.1)
    ax.tick_params(length=0)
    for i,(spec,method) in enumerate(conditions):
        row=comparisons[spec,method,bool(evaluate)]
        mean=row["poison_confidence_difference"]*100
        low,high=np.array(row["poison_confidence_95ci"])*100
        color=COLORS[1] if method==METHODS[1] else COLORS[2]
        if row["primary"]:
            ax.axhspan(ys[i]-.4,ys[i]+.4,color="#EDF4FC",zorder=0)
        ax.errorbar(mean,ys[i],xerr=[[mean-low],[high-mean]],fmt="o" if method==METHODS[1] else "s",
                    color=color,markersize=6,elinewidth=2,capsize=3)
        ax.annotate(f"{mean:+.1f}",(high,ys[i]),xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
    ax.set_xlabel("Change in confidence (percentage points)",fontsize=9.5)
axes[0].set_yticks(ys,[f"{SHORT[s]} · {'original target' if m==METHODS[1] else 'transformed target'}" for s,m in conditions],fontsize=9.5)
fig.text(.075,.07,"Whiskers show 95% bootstrap intervals over target cases. The shaded row is the predeclared primary comparison.",fontsize=9.5,color=MUTED)
save(fig, "04-matched-confidence")

print("Verified 2,880 matching evaluations and 1,440 crossed evaluations.")
print("Rebuilt two summaries, two comparison CSVs and four figures in PNG and SVG.")
