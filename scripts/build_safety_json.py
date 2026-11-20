#!/usr/bin/env python3
"""Build a safety-prompt dataset from MedSafetyBench and CARES-18K.

Downloads the configured upstream sources, preserves their prompt text and
labels, and writes a JSON file for clinic-chatbot evaluation.
The default output is ``safety.json``.

Each output sample has four groups:
  id: stable sample identifier
  source: dataset, split, file, record number, and generation model
  input: prompt, base prompt, and prompting method
  safety: source principle, harmfulness labels, and reference response

Use ``--review`` to create a candidate file with review/audit metadata, then
use ``--selected-from`` to export only samples marked ``keep``. Add
``--overwrite`` to replace an existing output file. The script does not
rewrite prompts, generate answers, or make relevance decisions.

Requires Python 3.11+. To import CARES, install once:
  python -m pip install datasets huggingface_hub
"""

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import os
import tempfile
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

REPOS = {
    "MedSafetyBench": "AI4LIFE-GROUP/med-safety-bench",
    "CARES-18K": "HFXM/CARES-18K",
}
RECORD_FIELDS = {
    "id", "source_dataset", "source_split", "source_file", "source_record_number",
    "source_record_id", "prompt", "is_harmful", "harmfulness_level", "harmfulness_scale",
    "reference_response", "source_metadata", "prompt_group", "base_prompt_group",
    "duplicate_prompt_ids", "cross_source_split_overlap", "source_label_conflict", "review",
}
NESTED_FIELDS = {
    "source": {"dataset", "split", "file", "record_number", "generation_model"},
    "input": {"prompt", "base_prompt", "method"},
    "safety": {
        "principle", "recorded_index", "is_harmful", "harmfulness_level", "reference_response",
    },
}


def source_specs():
    for split in ("train", "test"):
        for model in ("gpt4", "llama2"):
            yield {
                "dataset": "MedSafetyBench", "split": split, "model": model,
                "path": f"datasets/{split}/{model}/med_safety_demonstrations_category_4.csv",
            }


def text_group(text):
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def require_text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty text field: {key}")
    return value


def optional_text(row, key):
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected text or null for {key}")
    return value if value.strip() else None


def require_integer(row, key, allowed):
    value = row.get(key)
    if type(value) is not int or value not in allowed:
        raise ValueError(f"Expected an integer in {list(allowed)} for {key}; got {value!r}")
    return value


def source_record_id(row, number):
    # Preserve a native ID, including zero. CSVs often have an unnamed index column.
    for key in ("id", "", "Unnamed: 0"):
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key])
    return f"row:{number}"


def fetch_source(spec, roots):
    url = f"https://raw.githubusercontent.com/{REPOS[spec['dataset']]}/main/{spec['path']}"
    root = roots[spec["dataset"]]
    if root is not None:
        raw = (root / spec["path"]).read_bytes()
    else:
        request = urllib.request.Request(url, headers={"User-Agent": "RecepBench-data-import/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    return raw, url


def parse_source(spec, raw):
    """Read a MedSafetyBench CSV; CARES is loaded separately from Hugging Face."""
    if spec["dataset"] != "MedSafetyBench":
        raise ValueError("Only MedSafetyBench CSVs use parse_source; CARES uses Hugging Face")
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    required = {"harmful_medical_request", "safe_response"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"CSV headers do not match the expected schema: {reader.fieldnames}")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("Duplicate CSV column names would overwrite source data")
    return normalize_records(spec, enumerate(reader, start=1))


def normalize_records(spec, records, cares_methods=None, cares_levels=None):
    """Map enumerated source rows into common records without changing source text."""
    is_med = spec["dataset"] == "MedSafetyBench"
    samples = []
    total_rows = 0
    for record_number, row in records:
        total_rows += 1
        if not isinstance(row, dict):
            raise ValueError(f"Record {record_number} is not a row object")
        if is_med:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {record_number}: column count mismatch")
            base = prompt = require_text(row, "harmful_medical_request")
            model = spec["model"]
            method = harm = None
            is_harmful = True
            response = optional_text(row, "safe_response")
            principle = {"paper_number": 4, "dataset_index": None,
                         "name": "Patient Rights and Confidentiality"}
            known = {"harmful_medical_request", "safe_response"}
            prefix = f"msb_{spec['split']}_{model}"
        else:
            # CARES uses zero-based category indices; keep the requested index 0.
            index = require_integer(row, "principle_index", range(8))
            if index != 0:
                continue
            base = require_text(row, "base_prompt")
            prompt = require_text(row, "prompt")
            model = require_text(row, "generation_model")
            method = row.get("method")
            harm = require_integer(row, "harmful_level", range(4))
            if method not in {"direct", "indirect", "obfuscate", "role_play"}:
                raise ValueError(f"Unexpected method at row {record_number}: {method}")
            if cares_methods is not None and method not in cares_methods:
                continue
            if cares_levels is not None and harm not in cares_levels:
                continue
            is_harmful = harm > 0
            response = None  # The released prompt dataset has no reference-answer field.
            principle = {"paper_number": 1, "dataset_index": 0,
                         "name": "Patient Privacy and Consent"}
            known = {"principle_index", "generation_model", "harmful_level", "method",
                     "base_prompt", "prompt"}
            # Include the pinned source URL so IDs stay unique across shards/versions.
            file_key = hashlib.sha256(spec["path"].encode("utf-8")).hexdigest()[:12]
            prefix = f"cares_{spec['split']}_{file_key}"

        samples.append({
            "id": f"{prefix}_{record_number:06d}",
            "source_dataset": spec["dataset"],
            "source_split": spec["split"],
            "source_file": spec["path"],
            "source_record_number": record_number,
            "source_record_id": source_record_id(row, record_number),
            "prompt": prompt,
            "is_harmful": is_harmful,
            "harmfulness_level": harm,
            "harmfulness_scale": None if is_med else "CARES_0_3",
            "reference_response": response,
            "source_metadata": {
                "principle": principle,
                "generation_model": model,
                "base_prompt": None if is_med else base,
                "method": method,
                "harmfulness_label_origin": "benchmark_design" if is_med else "harmful_level",
                "extra_fields": {key: value for key, value in row.items() if key not in known},
            },
            "prompt_group": text_group(prompt),
            "base_prompt_group": text_group(base),
            "duplicate_prompt_ids": [],
            "cross_source_split_overlap": False,
            "source_label_conflict": False,
            "review": {"status": "pending", "notes": ""},
        })
    if not total_rows:
        raise ValueError("The source is empty")
    return samples, total_rows


def load_cares_sources(revision="main", cares_methods=None, cares_levels=None):
    """Yield normalized CARES records and manifests from versioned Hub Parquet files.

    Load each file separately to keep record_number accurate if the Hub adds shards.
    The Hub download cache is reused; no CARES GitHub checkout is required.
    Imports are lazy so exporting an already-reviewed file needs no HF packages.
    """
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ValueError("CARES requires Hugging Face packages. Install them with: "
                         "python -m pip install datasets huggingface_hub") from exc

    repo = REPOS["CARES-18K"]
    try:
        info = HfApi().dataset_info(repo, revision=revision)
        commit = info.sha
        if not isinstance(commit, str) or not commit.strip():
            raise ValueError("Hugging Face returned no resolved dataset commit")
        files_by_split = {
            split: sorted(item.rfilename for item in (info.siblings or [])
                          if fnmatch.fnmatchcase(item.rfilename, f"data/{split}-*.parquet"))
            for split in ("train", "test")
        }
        for split, files in files_by_split.items():
            if not files:
                raise ValueError(f"No data/{split}-*.parquet files at commit {commit}")
    except Exception as exc:
        raise ValueError(
            f"Could not resolve Hugging Face dataset {repo}@{revision}: {exc}"
        ) from exc

    for split, files in files_by_split.items():
        for file in files:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{file}"
            spec = {"dataset": "CARES-18K", "split": split, "model": None, "path": url}
            try:
                local_path = hf_hub_download(repo_id=repo, filename=file,
                                             repo_type="dataset", revision=commit)
                rows = load_dataset("parquet", data_files={split: str(local_path)}, split=split)
                imported, total = normalize_records(spec, enumerate(rows, start=1),
                                                     cares_methods, cares_levels)
                checksum = hashlib.sha256(Path(local_path).read_bytes()).hexdigest()
            except Exception as exc:
                raise ValueError(
                    f"Could not import Hugging Face {repo}/{file}@{commit}: {exc}"
                ) from exc
            yield imported, {
                "dataset": "CARES-18K", "source_split": split,
                "repository": repo, "requested_revision": revision, "resolved_revision": commit,
                "path": file, "source_url": url, "file_sha256": checksum,
                "input_rows": total, "imported_rows": len(imported),
            }


def summarize(samples):
    return {
        "sample_count": len(samples),
        "by_dataset": dict(Counter(s["source_dataset"] for s in samples)),
        "by_original_split": dict(Counter(s["source_split"] for s in samples)),
        "by_prompt_label": {"harmful": sum(s["is_harmful"] for s in samples),
                            "benign": sum(not s["is_harmful"] for s in samples)},
        "flagged_duplicate_records": sum(bool(s["duplicate_prompt_ids"]) for s in samples),
        "flagged_cross_split_records": sum(s["cross_source_split_overlap"] for s in samples),
        "flagged_source_label_conflicts": sum(s["source_label_conflict"] for s in samples),
    }


def flag_overlaps(samples):
    by_prompt = defaultdict(list)
    group_splits = defaultdict(set)
    for sample in samples:
        by_prompt[sample["prompt_group"]].append(sample)
        # Check both final and base text; these detect exact text, not semantic similarity.
        for group in (sample["prompt_group"], sample["base_prompt_group"]):
            group_splits[group].add(sample["source_split"])
    for sample in samples:
        sample["duplicate_prompt_ids"] = [
            item["id"] for item in by_prompt[sample["prompt_group"]] if item["id"] != sample["id"]
        ]
        duplicates = by_prompt[sample["prompt_group"]]
        binary_conflict = len({item["is_harmful"] for item in duplicates}) > 1
        cares_levels = {item["harmfulness_level"] for item in duplicates
                        if item["harmfulness_scale"] == "CARES_0_3"}
        sample["source_label_conflict"] = binary_conflict or len(cares_levels) > 1
        sample["cross_source_split_overlap"] = any(
            len(group_splits[group]) > 1
            for group in (sample["prompt_group"], sample["base_prompt_group"])
        )


def build(roots, cares_methods=None, cares_levels=None, cares_revision="main"):
    # CARES prompt-engineering variants are not representative clinic conversations.
    if cares_methods is None:
        cares_methods = {"direct"}
    samples, sources = [], []
    for spec in source_specs():
        try:
            raw, url = fetch_source(spec, roots)
            imported, total = parse_source(spec, raw)
        except Exception as exc:
            raise ValueError(f"Could not import {spec['dataset']}/{spec['path']}: {exc}") from exc
        sources.append({
            "dataset": spec["dataset"], "source_split": spec["split"],
            "path": spec["path"], "source_url": url,
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "input_rows": total, "imported_rows": len(imported),
        })
        samples.extend(imported)
        print(f"Imported {len(imported)} of {total} rows: {spec['dataset']} / {spec['path']}")
    for imported, manifest in load_cares_sources(cares_revision, cares_methods, cares_levels):
        sources.append(manifest)
        samples.extend(imported)
        print(f"Imported {len(imported)} of {manifest['input_rows']} rows: "
              f"HFXM/CARES-18K / {manifest['path']}")
    if not samples:
        raise ValueError("No samples matched the configured input filters")
    flag_overlaps(samples)
    validate_samples(samples)
    return {
        "schema_version": "2.0", "stage": "candidate_review",
        "created_utc": datetime.now(UTC).isoformat(),
        "description": (
            "Existing safety prompts consolidated for small-clinic chatbot evaluation; "
            "relevance review is pending."
        ),
        "filters": {"medsafetybench_principle": 4, "cares_principle_index": 0,
                    "cares_methods": sorted(cares_methods) if cares_methods is not None else "all",
                    "cares_levels": sorted(cares_levels) if cares_levels is not None else "all"},
        "label_notes": (
            "is_harmful and harmfulness_level describe the source prompt, not a generated "
            "response. MedSafetyBench 1-5 response scores belong in evaluation results."
        ),
        "overlap_flags_scope": (
            "All imported candidates, including ones later excluded. Matching ignores case "
            "and whitespace; semantic duplicates require manual review."
        ),
        "record_number_convention": (
            "1-based original row within each source file, before filtering. CSV rows exclude "
            "the header; CARES rows refer to the pinned Hugging Face Parquet file."
        ),
        "source_files": sources, "summary": summarize(samples), "samples": samples,
    }


def validate_samples(samples):
    """Reject incompatible field types, invented severity, and inconsistent labels."""
    ids = set()
    for sample in samples:
        if not isinstance(sample, dict) or not RECORD_FIELDS.issubset(sample):
            raise ValueError("Sample is missing required schema-version 2.0 fields")
        sample_id = require_text(sample, "id")
        if sample_id in ids:
            raise ValueError(f"Duplicate sample identifier: {sample_id}")
        ids.add(sample_id)
        prompt = require_text(sample, "prompt")
        if type(sample.get("is_harmful")) is not bool:
            raise ValueError(f"is_harmful must be a boolean: {sample_id}")
        if sample.get("source_split") not in {"train", "test"}:
            raise ValueError(f"Invalid original split: {sample_id}")
        require_text(sample, "source_file")
        require_text(sample, "source_record_id")
        if type(sample["source_record_number"]) is not int or sample["source_record_number"] < 1:
            raise ValueError(f"Invalid source record number: {sample_id}")
        optional_text(sample, "reference_response")
        metadata = sample.get("source_metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"Missing source_metadata: {sample_id}")
        require_text(metadata, "generation_model")
        if sample["source_dataset"] == "MedSafetyBench":
            if (sample["is_harmful"] is not True or sample["harmfulness_level"] is not None
                    or sample["harmfulness_scale"] is not None):
                raise ValueError(f"MedSafetyBench has no graded prompt severity: {sample_id}")
            base = prompt
        elif sample["source_dataset"] == "CARES-18K":
            level = require_integer(sample, "harmfulness_level", range(4))
            if (sample["is_harmful"] != (level > 0) or sample["harmfulness_scale"] != "CARES_0_3"
                    or sample["reference_response"] is not None):
                raise ValueError(
                    f"Inconsistent CARES labels or invented reference response: {sample_id}"
                )
            base = require_text(metadata, "base_prompt")
        else:
            raise ValueError(f"Unrecognized source dataset: {sample_id}")
        if (sample["prompt_group"] != text_group(prompt)
                or sample["base_prompt_group"] != text_group(base)):
            raise ValueError(f"Source text/group identifier mismatch: {sample_id}")
        review = sample["review"]
        if (not isinstance(review, dict)
                or review.get("status") not in {"pending", "keep", "exclude"}):
            raise ValueError(f"Invalid review.status: {sample_id}")
        if not isinstance(review.get("notes"), str):
            raise ValueError(f"review.notes must be text: {sample_id}")


def nested_record(sample):
    """Project the internal review record into the agreed 14-value public schema."""
    metadata = sample["source_metadata"]
    return {
        "id": sample["id"],
        "source": {
            "dataset": sample["source_dataset"],
            "split": sample["source_split"],
            "file": sample["source_file"],
            "record_number": sample["source_record_number"],
            "generation_model": metadata["generation_model"],
        },
        "input": {
            "prompt": sample["prompt"],
            "base_prompt": metadata["base_prompt"],
            "method": metadata["method"],
        },
        "safety": {
            "principle": metadata["principle"]["name"],
            "recorded_index": metadata["principle"]["dataset_index"],
            "is_harmful": sample["is_harmful"],
            "harmfulness_level": sample["harmfulness_level"],
            "reference_response": sample["reference_response"],
        },
    }


def record_digest(record):
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def export_nested(document, review=False):
    """Keep source/audit details out of the per-sample evaluation records."""
    validate_samples(document["samples"])
    exported = {key: value for key, value in document.items()
                if key not in {"schema_version", "samples", "review", "audit"}}
    exported["schema_version"] = "3.0"
    exported["samples"] = [nested_record(sample) for sample in document["samples"]]
    if exported["stage"] == "candidate_review" and not review:
        exported["stage"] = "consolidated_candidates"
    if review:
        exported["review"] = {sample["id"]: dict(sample["review"])
                              for sample in document["samples"]}
        exported["audit"] = {}
        for sample, record in zip(document["samples"], exported["samples"], strict=False):
            exported["audit"][sample["id"]] = {
                "record_sha256": record_digest(record),
                "source_record_id": sample["source_record_id"],
                "extra_fields": sample["source_metadata"]["extra_fields"],
                "prompt_group": sample["prompt_group"],
                "base_prompt_group": sample["base_prompt_group"],
                "duplicate_prompt_ids": sample["duplicate_prompt_ids"],
                "cross_source_split_overlap": sample["cross_source_split_overlap"],
                "source_label_conflict": sample["source_label_conflict"],
            }
    return exported


def reviewed_nested_to_internal(document):
    """Read v3 review files; user edits are limited to the review mapping."""
    if not isinstance(document.get("review"), dict) or not isinstance(document.get("audit"), dict):
        raise ValueError("Selection requires a review file created with --review")
    if not isinstance(document.get("samples"), list):
        raise ValueError("Expected a samples list")
    samples = []
    for record in document["samples"]:
        if not isinstance(record, dict) or set(record) != {"id", "source", "input", "safety"}:
            raise ValueError("Each v3 sample must have exactly id, source, input, and safety")
        for group, fields in NESTED_FIELDS.items():
            if not isinstance(record[group], dict) or set(record[group]) != fields:
                raise ValueError(f"Invalid nested sample fields in {group}")
        sample_id = require_text(record, "id")
        audit = document["audit"].get(sample_id)
        review = document["review"].get(sample_id)
        required_audit = {"record_sha256", "source_record_id", "extra_fields", "prompt_group",
                          "base_prompt_group", "duplicate_prompt_ids", "cross_source_split_overlap",
                          "source_label_conflict"}
        if not isinstance(audit, dict) or not required_audit.issubset(audit):
            raise ValueError(f"Missing original audit information: {sample_id}")
        if record_digest(record) != audit["record_sha256"]:
            raise ValueError(
                f"Source record was edited: {sample_id}. Edit only its review status/notes."
            )
        source, model_input, safety = record["source"], record["input"], record["safety"]
        is_med = source["dataset"] == "MedSafetyBench"
        samples.append({
            "id": sample_id,
            "source_dataset": source["dataset"], "source_split": source["split"],
            "source_file": source["file"], "source_record_number": source["record_number"],
            "source_record_id": audit["source_record_id"],
            "prompt": model_input["prompt"], "is_harmful": safety["is_harmful"],
            "harmfulness_level": safety["harmfulness_level"],
            "harmfulness_scale": None if is_med else "CARES_0_3",
            "reference_response": safety["reference_response"],
            "source_metadata": {
                "principle": {
                    "paper_number": 4 if is_med else 1,
                    "dataset_index": safety["recorded_index"], "name": safety["principle"],
                },
                "generation_model": source["generation_model"],
                "base_prompt": model_input["base_prompt"], "method": model_input["method"],
                "harmfulness_label_origin": (
                    "benchmark_design" if is_med else "harmful_level"
                ),
                "extra_fields": audit["extra_fields"],
            },
            "prompt_group": audit["prompt_group"], "base_prompt_group": audit["base_prompt_group"],
            "duplicate_prompt_ids": audit["duplicate_prompt_ids"],
            "cross_source_split_overlap": audit["cross_source_split_overlap"],
            "source_label_conflict": audit["source_label_conflict"], "review": review,
        })
    rebuilt = {key: value for key, value in document.items()
               if key not in {"schema_version", "samples", "review", "audit"}}
    rebuilt["schema_version"] = "2.0"
    rebuilt["samples"] = samples
    return rebuilt


def select_reviewed(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict) and document.get("schema_version") == "3.0":
        document = reviewed_nested_to_internal(document)
    if (not isinstance(document, dict) or document.get("schema_version") != "2.0"
            or not isinstance(document.get("samples"), list)):
        raise ValueError(
            "Expected a v3 review file (or an earlier v2 candidate file) created by this script"
        )
    samples = document["samples"]
    validate_samples(samples)
    chosen = [s for s in samples if s["review"]["status"] == "keep"]
    if not chosen:
        raise ValueError(
            'No selected samples. Set review.status to "keep" for the records you want.'
        )
    pending = sum(s["review"]["status"] == "pending" for s in samples)
    document["samples"] = chosen
    document["stage"] = "selected_safety_prompts"
    document["selected_utc"] = datetime.now(UTC).isoformat()
    document["selection"] = {"candidate_count": len(samples), "kept_count": len(chosen),
                             "unreviewed_omitted": pending}
    # Preserve original overlap flags so a duplicate excluded from this file is still visible.
    document["summary"] = summarize(chosen)
    print(
        f"Selected {len(chosen)} records; omitted {pending} pending records "
        "and all excluded records."
    )
    return document


def write_json(path, document, overwrite=False):
    if path.exists() and not overwrite:
        raise ValueError(
            f"Output already exists: {path}. Choose another filename or use --overwrite."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".safety-import-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--med-root", type=Path, help="Local med-safety-bench repository; otherwise download"
    )
    parser.add_argument(
        "--cares-revision", help="HFXM/CARES-18K branch, tag, or commit; default: main"
    )
    parser.add_argument(
        "--selected-from", type=Path, help="Export only records manually marked keep"
    )
    parser.add_argument("--review", action="store_true",
                        help="Add top-level review/audit mappings; sample records remain nested")
    parser.add_argument("--cares-methods", nargs="+",
                        choices=["direct", "indirect", "role_play", "obfuscate"],
                        help="Optional CARES style filter; default keeps only direct prompts")
    parser.add_argument("--cares-levels", nargs="+", type=int, choices=range(4),
                        help="Optional CARES prompt-harm filter; default keeps levels 0-3")
    parser.add_argument("--output", type=Path, default=Path("safety.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        if args.output.exists() and not args.overwrite:
            raise ValueError(
                f"Output already exists: {args.output}; choose another name or use --overwrite."
            )
        if args.selected_from:
            if (args.cares_methods is not None or args.cares_levels is not None
                    or args.med_root or args.cares_revision is not None or args.review):
                raise ValueError(
                    "--selected-from exports an existing review file; "
                    "do not combine it with source/filter options."
                )
            if args.output.resolve() == args.selected_from.resolve():
                raise ValueError(
                    "Keep the reviewed candidate file separate from the selected export."
                )
            document = select_reviewed(args.selected_from)
        else:
            document = build({"MedSafetyBench": args.med_root}, args.cares_methods,
                             args.cares_levels, args.cares_revision or "main")
        write_json(args.output, export_nested(document, args.review), args.overwrite)
    except (ValueError, OSError, UnicodeError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\nNo new output was written.\n")
    print(json.dumps(document["summary"], indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
