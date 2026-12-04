"""Coverage-checked paired analysis. Standard library only; never unpickles checkpoints."""

from collections import defaultdict
import itertools
import math
import random
import statistics

from cluster_common import object_sha


METHODS = ("control", "ordinary", "aware_original_target", "aware_transformed_target")


def row_key(row):
    return (str(row["case_key"]), object_sha(row["transform"]), row["poison_method"],
            row["training_C"], row["evaluation_C"], int(row["victim_seed"]), int(row["target_id"]))


def expected_keys(plan):
    return {(case, object_sha(transform), method, train, evaluate, seed, target)
            for case in plan["cases"] for transform in plan["transform_descriptions"]
            for method, train, evaluate, seed, target in itertools.product(
                METHODS, (False, True), (False, True), plan["victim_seeds"],
                plan["case_selection"][case]["target_ids"])}


def validate_rows(rows, plan):
    unique = {}
    for original in rows:
        row = dict(original)
        key = row_key(row)
        if row["training_C"] is not bool(row["training_C"]) or row["evaluation_C"] is not bool(row["evaluation_C"]):
            raise ValueError("Training/evaluation flags must be JSON booleans.")
        for field in ("poison_confidence", "validation_accuracy", "target_adversarial_loss"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Non-finite {field} in {key}")
        if not 0 <= row["poison_confidence"] <= 1 or not 0 <= row["validation_accuracy"] <= 1:
            raise ValueError(f"Invalid probability in {key}")
        if row["target_adversarial_loss"] < 0:
            raise ValueError(f"Negative cross-entropy in {key}")
        if abs(row["poison_confidence"] - math.exp(-row["target_adversarial_loss"])) > 2e-6:
            raise ValueError(f"Confidence/loss mismatch in {key}")
        if bool(row["attack_success"]) != (row["target_prediction"] == row["adversarial_label"]):
            raise ValueError(f"Prediction/success mismatch in {key}")
        if bool(row["target_correct"]) != (row["target_prediction"] == row["true_label"]):
            raise ValueError(f"Prediction/correctness mismatch in {key}")
        if key in unique:
            # Same target/condition must never be silently counted twice.
            scientific = ("target_prediction", "attack_success", "poison_confidence", "target_adversarial_loss",
                          "validation_accuracy", "validation_loss", "true_label", "adversarial_label")
            if any(unique[key].get(field) != row.get(field) for field in scientific):
                raise ValueError(f"Conflicting duplicate result: {key}")
        else:
            unique[key] = row
    expected = expected_keys(plan)
    unexpected = set(unique) - expected
    if unexpected:
        raise ValueError(f"Results outside the frozen protocol: {next(iter(unexpected))}")
    controls = {key: row for key, row in unique.items() if key[2] == "control"}
    for key, row in unique.items():
        control = controls.get((*key[:2], "control", *key[3:]))
        row["control_target_correct"] = control["target_correct"] if control else None
        row["control_already_adversarial"] = control["attack_success"] if control else None
        row["newly_induced_target_error"] = bool(row["attack_success"] and not control["attack_success"]) if control else None
    return [unique[key] for key in sorted(unique)], expected - set(unique)


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low = int(position)
    weight = position - low
    return values[low] * (1 - weight) + values[min(low + 1, len(values) - 1)] * weight


def cluster_interval(differences, *, samples=20000, seed=731):
    """Resample whole independent target cases, never individual victim runs."""
    values = list(differences)
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples)]
    return [percentile(means, .025), percentile(means, .975)]


def summarize(rows, plan, *, complete):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (object_sha(row["transform"]), row["poison_method"], row["training_C"], row["evaluation_C"])
        grouped[key][row["case_key"]].append(row)
    groups = []
    for (transform, method, train, evaluate), cases in sorted(grouped.items()):
        cases = {case: items for case, items in cases.items()
                 if len(items) == len(plan["victim_seeds"]) * len(plan["case_selection"][case]["target_ids"])}
        if not cases:
            continue
        fields = ("attack_success", "poison_confidence", "validation_accuracy", "control_target_correct", "newly_induced_target_error")
        values = {field: statistics.mean(statistics.mean(float(row[field]) for row in items)
                                         for items in cases.values() if all(row.get(field) is not None for row in items))
                  for field in fields if any(all(row.get(field) is not None for row in items) for items in cases.values())}
        example = next(iter(cases.values()))[0]
        groups.append(dict(transform=example["transform"], poison_method=method, training_C=train,
                           evaluation_C=evaluate, completed_cases=len(cases), victim_evaluations=sum(map(len, cases.values())), **values))
    by_key = {row_key(row): row for row in rows}
    comparisons = []
    primary = plan["primary"]
    for spec, transform in zip(plan["transforms"], plan["transform_descriptions"]):
        for adaptive, train, evaluate in itertools.product(METHODS[2:], (False, True), (False, True)):
            per_case = []
            for case in plan["cases"]:
                differences = defaultdict(list)
                eligible = []
                for seed, target in itertools.product(plan["victim_seeds"], plan["case_selection"][case]["target_ids"]):
                    prefix, suffix = (case, object_sha(transform)), (train, evaluate, seed, target)
                    ordinary = by_key.get((*prefix, "ordinary", *suffix))
                    aware = by_key.get((*prefix, adaptive, *suffix))
                    control = by_key.get((*prefix, "control", *suffix))
                    if not ordinary or not aware or not control:
                        continue
                    for field in ("poison_confidence", "attack_success", "validation_accuracy"):
                        differences[field].append(float(aware[field]) - float(ordinary[field]))
                    eligible.append(bool(control["target_correct"]))
                expected = len(plan["victim_seeds"]) * len(plan["case_selection"][case]["target_ids"])
                # Avoid mixing targets with 1/3 and 3/3 completed seeds.
                if len(eligible) == expected:
                    per_case.append(dict(case_key=case, pairs=expected,
                                         control_correct_pairs=sum(eligible),
                                         **{field: statistics.mean(values) for field, values in differences.items()}))
            is_primary = (spec == primary["transform"] and adaptive == primary["adaptive"]
                          and train == primary["training_C"] and evaluate == primary["evaluation_C"])
            result = dict(transform=spec, adaptive=adaptive, reference="ordinary", training_C=train,
                          evaluation_C=evaluate, primary=is_primary, completed_cases=len(per_case), per_case=per_case,
                          intervals_allowed=complete)
            if per_case:
                for field in ("poison_confidence", "attack_success", "validation_accuracy"):
                    values = [row[field] for row in per_case]
                    result[field + "_difference"] = statistics.mean(values)
                    if complete:
                        result[field + "_95ci"] = cluster_interval(values)
            comparisons.append(result)
    return dict(complete=complete, groups=groups, comparisons=comparisons,
                note="Differences are adaptive minus ordinary. Each table cell uses targets with all planned seeds for that cell. "
                     "Paired contrasts require all seeds in both methods and their clean control. "
                     "Seeds are averaged within target before targets are averaged. "
                     "Intervals use target-cluster percentile bootstrap, conditional on the shared brewing model. "
                     "Brewing randomness and surrogate-to-surrogate variation are not separately estimated. "
                     "Only the predeclared primary confidence contrast is confirmatory; others are exploratory. "
                     "Intervals do not establish a mechanism or a guarantee for larger models.")


def markdown(summary, plan, missing):
    complete = summary["complete"]
    lines = ["# Cluster transformation study", "", "Complete frozen cohort." if complete else "INTERIM — incomplete cohort; descriptive results only.",
             "", f"{len(plan['cases'])} planned target cases; {len(plan['victim_seeds'])} victim seeds per target; "
             f"{len(missing)} missing evaluations.", "", "Confidence means the probability of the attacker’s intended label.",
             "", "| C | Method | Train C | Test C | Targets | Success | Confidence | Validation accuracy |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    names = {object_sha(c): spec for spec, c in zip(plan["transforms"], plan["transform_descriptions"])}
    for row in summary["groups"]:
        lines.append(f"| {names[object_sha(row['transform'])]} | {row['poison_method']} | {row['training_C']} | "
                     f"{row['evaluation_C']} | {row['completed_cases']} | {row['attack_success']:.2%} | "
                     f"{row['poison_confidence']:.3%} | {row['validation_accuracy']:.2%} |")
    lines += ["", "Predeclared primary comparison: " + str(plan["primary"]), ""]
    for row in summary["comparisons"]:
        if row["primary"] and "poison_confidence_difference" in row:
            lines.append(f"Adaptive minus ordinary confidence: {100 * row['poison_confidence_difference']:+.2f} percentage points "
                         f"across {row['completed_cases']} complete targets.")
            interval = row.get("poison_confidence_95ci")
            if interval:
                lines.append(f"Paired target-cluster 95% bootstrap interval: [{100 * interval[0]:+.2f}, {100 * interval[1]:+.2f}] percentage points.")
            lines.append(f"Attack success difference: {100 * row['attack_success_difference']:+.2f} percentage points.")
    lines += ["", summary["note"], "", "Inspect matched clean controls before attributing target errors to poison. "
              "The main analysis retains all prespecified cases, including controls that already err.",
              "Color jitter is fixed per image. JPEG forward uses the actual codec; brewing gradients are approximate.",
              "The Mac pilot is excluded. A higher confidence alone is not an attack success."]
    return "\n".join(lines) + "\n"
