#!/usr/bin/env bash

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${EVAL_ROOT}"

# Inference path: JSONL file path or model inference dir path
### - Directly give the JSONL path if eval acc of a specific dataset
### - Give only model dir without JSONL path if eval vision-dependent acc
JSONL_PATH=""

# Default values
N_ROLLOUT=8
OUTPUT_DIR="./eval_results"
ACC_FUNCTION_TYPE="boxed_math"
BATCH_DIR=""
FILE_SPECIFIED=false
DIR_SPECIFIED=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    echo "Usage: bash run_eval.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -f, --file JSONL_PATH         Path to JSONL file with model responses"
    echo "  -d, --dir DIR_PATH            Recursively evaluate all JSONL files under DIR_PATH"
    echo "  -a, --acc-func FUNC_TYPE      Accuracy function type (default: boxed_math)"
    echo "  -n, --n-rollout N             Number of rollouts to evaluate (default: 8)"
    echo "  -o, --output-dir DIR          Output directory for results (default: ./eval_results)"
    echo "  -s, --script SCRIPT_PATH      Path to evaluation script (default: run_eval.py)"
    echo "  -h, --help                    Show this help message"
    echo ""
    echo "Examples:"
    echo "  bash run_eval.sh -f responses.jsonl"
    echo "  bash run_eval.sh -f responses.jsonl -n 16 -a boxed_math"
    echo "  bash run_eval.sh --file /path/to/responses.jsonl --output-dir ./results"
    echo "  bash run_eval.sh --dir infer_outputs/NAS-PO-GRPO-Qwen3-VL-8B"
}

# Parse command line arguments
PYTHON_SCRIPT="./naspo_eval/run_eval.py"
while [[ $# -gt 0 ]]; do
    case $1 in
        -f|--file)
            JSONL_PATH="$2"
            FILE_SPECIFIED=true
            shift 2
            ;;
        -d|--dir)
            BATCH_DIR="$2"
            DIR_SPECIFIED=true
            shift 2
            ;;
        -a|--acc-func)
            ACC_FUNCTION_TYPE="$2"
            shift 2
            ;;
        -n|--n-rollout)
            N_ROLLOUT="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -s|--script)
            PYTHON_SCRIPT="$2"
            shift 2
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Validate arguments
if [[ "$FILE_SPECIFIED" == true && "$DIR_SPECIFIED" == true ]]; then
    print_error "--file and --dir cannot be used together."
    show_usage
    exit 1
fi

# Check if Python script exists
if [[ ! -f "$PYTHON_SCRIPT" ]]; then
    print_error "Python evaluation script not found: $PYTHON_SCRIPT"
    print_info "Make sure run_eval.py is in the current directory or specify the correct path with -s"
    exit 1
fi

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

print_eval_summary_from_output() {
    local output_file="$1"

    if [[ -f "$output_file" ]]; then
        print_info "Evaluation Summary:"
        RESULT_FILE="$output_file" python - <<'PY'
import json
import os

try:
    with open(os.environ["RESULT_FILE"], 'r') as f:
        data = json.load(f)
    print(f"Test Samples: {int(data.get('total_examples', 0) / data.get('n_rollout', 1))}")
    print(f"  Total Examples: {data.get('total_examples', 'N/A')}")
    print(f"  Number of Rollout: {data.get('n_rollout', 'N/A')}")
    print(f"  Mean Accuracy @ {data.get('n_rollout', 'N/A')}: {data.get('avg_mean_accuracy', 0) * 100:.10f} %")
except Exception as e:
    print(f"  Could not parse results: {e}")
PY
    fi
}

evaluate_one_path() {
    local jsonl_path="$1"
    local output_file="$2"

    print_info "Starting evaluation..."
    print_info "JSONL file: $jsonl_path"
    print_info "Accuracy function: $ACC_FUNCTION_TYPE"
    print_info "Number of rollouts: $N_ROLLOUT"
    print_info "Output file: $output_file"

    python "$PYTHON_SCRIPT" \
        --jsonl_path "$jsonl_path" \
        --acc_function_type "$ACC_FUNCTION_TYPE" \
        --n_rollout "$N_ROLLOUT" \
        --output_path "$output_file"

    local status=$?

    if [[ $status -eq 0 ]]; then
        print_success "Evaluation completed successfully!"
        print_info "Results saved to: $output_file"
        print_eval_summary_from_output "$output_file"
        return 0
    else
        print_error "Evaluation failed!"
        return 1
    fi
}

extract_metrics_tsv() {
    local output_file="$1"
    RESULT_FILE="$output_file" python - <<'PY'
import json
import os

try:
    with open(os.environ["RESULT_FILE"], 'r') as f:
        data = json.load(f)
    total_examples = data.get('total_examples', 0)
    n_rollout = data.get('n_rollout', 1)
    test_samples = int(total_examples / n_rollout) if n_rollout else 0
    mean_acc = data.get('avg_mean_accuracy', 0) * 100
    print(f"{test_samples}\t{total_examples}\t{n_rollout}\t{mean_acc:.10f}")
except Exception:
    print("N/A\tN/A\tN/A\tN/A")
PY
}

if [[ "$DIR_SPECIFIED" == true ]]; then
    if [[ ! -d "$BATCH_DIR" ]]; then
        print_error "Directory not found: $BATCH_DIR"
        exit 1
    fi

    mapfile -d '' JSONL_FILES < <(find "$BATCH_DIR" -type f -name "*.jsonl" -print0 | sort -z)

    if [[ ${#JSONL_FILES[@]} -eq 0 ]]; then
        print_error "No JSONL files found in directory: $BATCH_DIR"
        exit 1
    fi

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    BATCH_SUMMARY_FILE="$OUTPUT_DIR/batch_eval_summary_${TIMESTAMP}.tsv"

    echo -e "jsonl_path\toutput_file\ttest_samples\ttotal_examples\tn_rollout\tmean_accuracy_percent\tstatus" > "$BATCH_SUMMARY_FILE"

    total_count=${#JSONL_FILES[@]}
    success_count=0
    fail_count=0

    print_info "Batch mode enabled. Found $total_count JSONL files under: $BATCH_DIR"

    for idx in "${!JSONL_FILES[@]}"; do
        jsonl_file="${JSONL_FILES[$idx]}"
        rel_path="${jsonl_file#$BATCH_DIR/}"
        safe_name=$(echo "$rel_path" | sed -e 's#[/ ]#_#g' -e 's#[^A-Za-z0-9._-]#_#g' -e 's#\.jsonl$##')
        output_file="$OUTPUT_DIR/${safe_name}_eval_${TIMESTAMP}.json"

        print_info "[$((idx + 1))/$total_count] Evaluating: $jsonl_file"

        if evaluate_one_path "$jsonl_file" "$output_file"; then
            metrics=$(extract_metrics_tsv "$output_file")
            echo -e "${jsonl_file}\t${output_file}\t${metrics}\tSUCCESS" >> "$BATCH_SUMMARY_FILE"
            ((success_count++))
        else
            echo -e "${jsonl_file}\t${output_file}\tN/A\tN/A\tN/A\tN/A\tFAILED" >> "$BATCH_SUMMARY_FILE"
            ((fail_count++))
        fi
    done

    print_info "Batch evaluation finished."
    print_info "Success: $success_count, Failed: $fail_count, Total: $total_count"
    print_info "Batch summary saved to: $BATCH_SUMMARY_FILE"

    if [[ $fail_count -gt 0 ]]; then
        exit 1
    fi

    exit 0
fi

if [[ -z "$JSONL_PATH" ]]; then
    print_error "JSONL file path is required in single-file mode!"
    show_usage
    exit 1
fi

if [[ ! -f "$JSONL_PATH" && ! -d "$JSONL_PATH" ]]; then
    print_error "Input path not found: $JSONL_PATH"
    exit 1
fi

# Single-file mode (original behavior)
FILENAME=$(basename "$JSONL_PATH")
if [[ "$FILENAME" == *.jsonl ]]; then
    FILENAME="${FILENAME%.jsonl}"
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_FILE="$OUTPUT_DIR/${FILENAME}_eval_${TIMESTAMP}.json"

evaluate_one_path "$JSONL_PATH" "$OUTPUT_FILE"
exit $?
