"""Freeze and analyze crossed-transform experiments using saved adaptive poisons."""

from collections import defaultdict
import datetime as dt
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics
import tempfile
from zoneinfo import ZoneInfo

from cluster_analysis import METHODS, cluster_interval, row_key, validate_rows
from cluster_common import PROJECT, file_sha, object_sha, physical_host, read_session, timestamp18, utc_now, write_json


ADAPTIVE = METHODS[2:]
TARGET_MODES = dict(zip(ADAPTIVE, ("original", "transformed")))
METRICS = ("attack_success", "poison_confidence")
PARIS = ZoneInfo("Europe/Paris")


def descriptions(plan):
    return dict(zip(plan["transforms"], plan["transform_descriptions"], strict=True))


def prepare(session, source_session, not_before):
    # Local imports keep remote status and analysis free of training dependencies.
    from cluster_collect import load_evaluations
    from experiment_pipeline import PIPELINE_VERSION, digest, model_digest, tensor_digest
    import torch

    source, original = read_session(source_session)
    if session == source or original.get("transfer"):
        raise ValueError("Choose a new transfer session and a completed matching-transform source study.")
    source_rows, _ = load_evaluations(source, original)
    references, missing = validate_rows(source_rows, original)
    if missing:
        raise ValueError(f"The matching-transform source is missing {len(missing)} evaluations.")
    first_seed = original["victim_seeds"][0]
    trained = {(row["case_key"], object_sha(row["transform"]), row["poison_method"]): Path(row["model_path"]).name
               for row in references if row["training_C"] and not row["evaluation_C"]
               and row["victim_seed"] == first_seed and row["poison_method"] in ADAPTIVE}
    environment = json.loads((source / "environment_lock.json").read_text())
    manifest_environment = {key: environment[key] for key in ("python", "torch", "torchvision", "pillow")}
    manifest_environment["device"] = "cuda"
    transforms = descriptions(original)
    if len(transforms) < 2:
        raise ValueError("The source study must have at least two transforms.")
    pairs = [list(pair) for pair in itertools.permutations(transforms, 2)]
    priority = set(list(transforms)[:2])
    pairs.sort(key=lambda pair: not set(pair) <= priority)
    release = source / "release"
    for relative, expected in original["release_files"].items():
        if file_sha(release / relative) != expected:
            raise ValueError(f"The source release differs from its frozen study at {relative}.")
    surrogate = torch.load(release / "shared_surrogate.pt", map_location="cpu", weights_only=True)
    surrogate_sha = model_digest(surrogate["model"])
    torch.set_num_threads(4)

    session.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".transfer-", dir=session.parent) as temporary:
        staged = Path(temporary) / session.name
        new_release = staged / "release"
        for relative in original["release_files"]:
            target = new_release / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release / relative, target)
        for relative in ("cluster_common.py", "cluster_worker.py", "cluster_runtime.py", "cluster_stop_guard.py", "cluster_transfer.py", "cluster_analysis.py"):
            shutil.copyfile(PROJECT / relative, new_release / relative)

        inputs = {}
        for host, cases in original["assignments"].items():
            folder = staged / "inputs" / host
            folder.mkdir(parents=True)
            for case in cases:
                selection = original["case_selection"][case]
                inputs[case] = {}
                for spec, description in transforms.items():
                    inputs[case][spec] = {}
                    for method, mode in TARGET_MODES.items():
                        manifest = dict(pipeline_version=PIPELINE_VERSION, environment=manifest_environment,
                                        recipe=original["full_recipe"], kind="poison", identity=original["dataset_identity"],
                                        selection=selection, method=method, transform=description, brewing_target=mode,
                                        clean_model_sha256=surrogate_sha)
                        filename = digest(manifest) + ".pt"
                        source_output = source / "machines" / host / "output"
                        destination = folder / filename
                        shutil.copyfile(source_output / "poisons" / filename, destination)
                        saved = torch.load(destination, map_location="cpu", weights_only=False)
                        delta = saved["delta"]
                        std = delta.new_tensor(original["dataset_identity"]["std"]).view(1, 3, 1, 1)
                        if (saved["manifest"] != manifest or saved.get("complete") is not True
                                or tuple(delta.shape) != (len(selection["poison_ids"]), 3, 32, 32)
                                or not torch.isfinite(delta).all()
                                or (delta * std).abs().max().item() > original["full_recipe"]["eps"] / 255 + 1e-6
                                or not math.isfinite(saved["matching_loss"])):
                            raise ValueError(f"Invalid saved poison for {case}, {spec}, {method}.")
                        delta_sha = tensor_digest(delta)
                        reference_model = source_output / "models" / trained[case, object_sha(description), method]
                        victim = torch.load(reference_model, map_location="cpu", weights_only=False)
                        if (victim["next_epoch"] != original["full_recipe"]["epochs"]
                                or victim["manifest"]["poison"] != dict(delta_sha256=delta_sha, ids=selection["poison_ids"])):
                            raise ValueError(f"Saved poison differs from the matching run for {case}, {spec}, {method}.")
                        inputs[case][spec][method] = dict(file=filename, sha256=file_sha(destination), delta_sha256=delta_sha)

        reference_file = staged / "reference_rows.json"
        write_json(reference_file, [row for row in references if row["training_C"]])
        transfer = dict(source_study_id=original["study_id"], pairs=pairs, poisons=inputs,
                        reference_sha256=file_sha(reference_file))
        plan = dict(original, name=session.name, created=utc_now(), not_before=timestamp18(not_before),
                    release_files={str(path.relative_to(new_release)): file_sha(path)
                                   for path in sorted(new_release.rglob("*")) if path.is_file()},
                    expected_rows=len(pairs) * len(ADAPTIVE) * 2 * len(original["victim_seeds"])
                    * sum(len(case["target_ids"]) for case in original["case_selection"].values()),
                    checkpoint_history=False, transfer=transfer,
                    inference_note="Exploratory crossed-transform comparisons on the original targets and victim seeds.")
        plan.pop("primary", None)
        plan.pop("study_id")
        plan["study_id"] = object_sha(plan)
        routes = {host: physical_host(original, host) for host in plan["hosts"]}
        write_json(staged / "host_routes.json", dict(study_id=plan["study_id"], routes=routes, events=[]))
        write_json(staged / "environment_lock.json", environment)
        write_json(staged / "study.json", plan)
        staged.rename(session)
    return read_session(session)


def verify_inputs(session, plan):
    transfer = plan["transfer"]
    if file_sha(session / "reference_rows.json") != transfer["reference_sha256"]:
        raise ValueError("The matching-transform reference results changed.")
    for host, cases in plan["assignments"].items():
        for case in cases:
            for methods in transfer["poisons"][case].values():
                for record in methods.values():
                    path = session / "inputs" / host / record["file"]
                    if file_sha(path) != record["sha256"]:
                        raise ValueError(f"Saved poison changed: {path}.")


def next_cutoff(now):
    now = now.astimezone(PARIS)
    if 8 <= now.hour < 18:
        raise ValueError("Launch the transfer study after 18:00 Paris time.")
    cutoff = now.replace(hour=8, minute=0, second=0, microsecond=0)
    return cutoff + dt.timedelta(days=1) if now.hour >= 18 else cutoff


def run_pair(runner, case, brew, victim, config, input_folder):
    from experiment_pipeline import tensor_digest
    from experiment_transforms import make_transform, transform_description
    import torch

    runner.check_time()
    context = runner.prepare_case(case)
    transform = make_transform(victim)
    description = transform_description(transform)
    if description != config["transfer"]["descriptions"][victim]:
        raise ValueError(f"Victim transform differs from the source study: {victim}.")
    for method in ADAPTIVE:
        record = config["transfer"]["poisons"][case][brew][method]
        path = input_folder / record["file"]
        if file_sha(path) != record["sha256"]:
            raise ValueError(f"Saved poison differs from the frozen input: {path.name}.")
        poison = torch.load(path, map_location="cpu", weights_only=False)
        delta = poison["delta"]
        if tensor_digest(delta) != record["delta_sha256"]:
            raise ValueError(f"Saved perturbation differs from the frozen input: {path.name}.")
        runner.active_method = method
        runner.transfer_source = dict(brew=brew, victim=victim, poison_sha256=record["sha256"])
        data = runner.training_data(context, transform, delta)
        poison_identity = dict(delta_sha256=record["delta_sha256"], ids=context["selection"]["poison_ids"])
        for seed in config["victim_seeds"]:
            runner.check_time()
            manifest = runner.manifest(kind="victim", identity=context["identity"], seed=int(seed),
                                       transform=description, poison=poison_identity)
            path, saved = runner.train_model(context, data, manifest, int(seed))
            runner.evaluate(context, transform, path, saved, method, True, int(seed), poison)


def tag_row(row, manifest, plan):
    provenance = manifest.get("transfer")
    if not provenance:
        raise ValueError("Transfer evaluation is missing its poison provenance.")
    brew, victim = provenance["brew"], provenance["victim"]
    case, method = row["case_key"], row["poison_method"]
    if ([brew, victim] not in plan["transfer"]["pairs"] or method not in ADAPTIVE
            or row["transform"] != descriptions(plan)[victim]
            or row["transform"] != manifest["transform"]
            or row["training_C"] is not True or manifest["train_c"] is not True
            or method != manifest["method"] or row["victim_seed"] != manifest["seed"]
            or row["brewing_target"] != TARGET_MODES[method]
            or provenance["poison_sha256"] != plan["transfer"]["poisons"][case][brew][method]["sha256"]):
        raise ValueError(f"Evaluation provenance disagrees with the transfer plan for {case}, {brew} → {victim}.")
    return dict(row, brew_transform=brew, victim_transform=victim, poison_sha256=provenance["poison_sha256"])


def validate(session, plan, rows):
    reference_file = session / "reference_rows.json"
    if file_sha(reference_file) != plan["transfer"]["reference_sha256"]:
        raise ValueError("The matching-transform reference results changed.")
    references = json.loads(reference_file.read_text())
    controls = [row for row in references if row["poison_method"] == "control"]
    checked = []
    for brew in plan["transforms"]:
        subset, _ = validate_rows(controls + [row for row in rows if row["brew_transform"] == brew], plan)
        checked.extend(row for row in subset if "brew_transform" in row)
    transform_hash = {spec: object_sha(description) for spec, description in descriptions(plan).items()}
    expected = {
        (brew, case, transform_hash[victim], method, True, evaluate, seed, target)
        for brew, victim in plan["transfer"]["pairs"] for case in plan["cases"]
        for method, evaluate, seed, target in itertools.product(
            ADAPTIVE, (False, True), plan["victim_seeds"], plan["case_selection"][case]["target_ids"])
    }
    keys = {(row["brew_transform"], *row_key(row)) for row in checked}
    if keys - expected or len(expected) != plan["expected_rows"]:
        raise ValueError("Transfer results or expected coverage differ from the frozen plan.")
    return checked, expected - keys, references


def summarize(rows, references, plan, complete):
    crossed = {(row["brew_transform"], *row_key(row)): row for row in rows}
    matched = {row_key(row): row for row in references}
    transform_hash = {spec: object_sha(description) for spec, description in descriptions(plan).items()}
    groups = []
    for (brew, victim), method, evaluate in itertools.product(plan["transfer"]["pairs"], ADAPTIVE, (False, True)):
        by_case = {}
        for case in plan["cases"]:
            samples = []
            for seed, target in itertools.product(plan["victim_seeds"], plan["case_selection"][case]["target_ids"]):
                suffix = (True, evaluate, seed, target)
                key = (case, transform_hash[victim], method, *suffix)
                if (brew, *key) not in crossed:
                    break
                ordinary_key = (case, transform_hash[victim], "ordinary", *suffix)
                samples.append(dict(wrong=crossed[brew, *key], matched=matched[key], ordinary=matched[ordinary_key]))
            else:
                by_case[case] = {
                    label: {metric: statistics.mean(float(sample[label][metric]) for sample in samples) for metric in METRICS}
                    for label in ("wrong", "matched", "ordinary")
                }
        if not by_case:
            continue
        values = list(by_case.values())
        means = {label: {metric: statistics.mean(case[label][metric] for case in values) for metric in METRICS}
                 for label in ("wrong", "matched", "ordinary")}
        contrasts = defaultdict(dict)
        for reference in ("matched", "ordinary"):
            for metric in METRICS:
                differences = [case["wrong"][metric] - case[reference][metric] for case in values]
                contrasts[reference][metric] = dict(difference=statistics.mean(differences))
                if complete:
                    contrasts[reference][metric]["95ci"] = cluster_interval(differences)
        groups.append(dict(brew=brew, victim=victim, brewing_target=TARGET_MODES[method], evaluation_C=evaluate,
                           completed_cases=len(by_case), means=means, contrasts=dict(contrasts), per_case=by_case))
    return dict(complete=complete, exploratory=True, source_study_id=plan["transfer"]["source_study_id"], groups=groups)


def markdown(summary, plan, missing):
    lines = [
        "# Wrong-transform poisoning study", "",
        "Complete cohort." if summary["complete"] else "Interim results from complete target–seed groups only.",
        "", f"{plan['expected_rows'] - len(missing)} of {plan['expected_rows']} crossed evaluations present.", "",
        "The victim transforms the poisoned training images in every row. At inference it uses the original image or its own transform.",
        "For brewing, 'transformed' means using the attacker's guessed transform on the target.",
        "Each result shows attack success rate / mean intended-label confidence.",
        "'Matched' uses the victim's transform during brewing and keeps the same target mode.",
        "", "| Guessed C | Victim C | Brewing target | Inference | Targets | Wrong guess | Matched | Ordinary | Δ success vs matched (pp) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for group in summary["groups"]:
        values = [" / ".join(f"{group['means'][label][metric]:.1%}" for metric in METRICS)
                  for label in ("wrong", "matched", "ordinary")]
        inference = "Victim C" if group["evaluation_C"] else "Original"
        delta = group["contrasts"]["matched"]["attack_success"]["difference"]
        lines.append(f"| {group['brew']} | {group['victim']} | {group['brewing_target']} | {inference} | "
                     f"{group['completed_cases']} | {' | '.join(values)} | {delta * 100:+.1f} |")
    lines += ["", "Differences are wrong guess minus the reference. Target cases are paired on victim seed.",
              "The JSON summary includes paired differences against both references for both metrics.",
              "For a complete run it includes exploratory 95% bootstrap intervals resampling whole target cases.", ""]
    return "\n".join(lines)
