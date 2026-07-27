import argparse
import json
from pathlib import Path
from statistics import mean


DATASETS = (
    ("MMK12", "NASPO_MMK12", "general"),
    ("Geo3K", "hiyouga_geometry3k", "general"),
    ("MathVerse", "AI4Math_MathVerse", "general"),
    ("MathVista", "AI4Math_MathVista", "general"),
    ("We-Math", "We-Math_We-Math", "general"),
    ("MMMU-Pro", "MMMU_MMMU_Pro", "vision-dependent"),
    ("MathVerse_V", "AI4Math_MathVerse_vision_dependent", "vision-dependent"),
    ("LogicVista", "lscpku_LogicVista", "vision-dependent"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate the eight NAS-PO Accuracy@8 result files.")
    parser.add_argument("--result-dir", type=Path, default=Path("eval_results"))
    parser.add_argument("--output", type=Path, default=Path("eval_results/summary.json"))
    args = parser.parse_args()

    files = list(args.result_dir.rglob("*.json"))
    scores: dict[str, float] = {}
    sources: dict[str, str] = {}
    missing: list[str] = []

    for display_name, file_token, _ in DATASETS:
        candidates = [
            path
            for path in files
            if file_token in path.name
            and not (display_name == "MathVerse" and "vision_dependent" in path.name)
            and path.resolve() != args.output.resolve()
        ]
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        selected = None
        selected_result = None
        for candidate in candidates:
            try:
                result = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if "avg_mean_accuracy" in result:
                selected = candidate
                selected_result = result
                break
        if selected is None or selected_result is None:
            missing.append(display_name)
            continue
        scores[display_name] = 100.0 * float(selected_result["avg_mean_accuracy"])
        sources[display_name] = str(selected)

    if missing:
        raise FileNotFoundError("Missing evaluation results for: " + ", ".join(missing))

    general = [scores[name] for name, _, group in DATASETS if group == "general"]
    vision = [scores[name] for name, _, group in DATASETS if group == "vision-dependent"]
    summary = {
        "metric": "mean response Accuracy@8 (%)",
        "datasets": scores,
        "general_mean": mean(general),
        "vision_dependent_mean": mean(vision),
        "overall_mean": mean(scores.values()),
        "source_files": sources,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
