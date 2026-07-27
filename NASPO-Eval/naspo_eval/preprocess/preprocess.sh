#!/usr/bin/env bash

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${EVAL_ROOT}"

# =============================================================================
# Download NAS-PO evaluation datasets from Hugging Face
# =============================================================================

# Configuration variables - MODIFY THESE AS NEEDED
REPO_ID="${REPO_ID:-ANke121/NASPO_eval}"
OUTPUT_DIR="${OUTPUT_DIR:-./data}"
AUTO_UNZIP="${AUTO_UNZIP:-true}"

# Available dataset splits (uncomment the one you want to download)
SPLIT_NAME="${SPLIT_NAME:-hiyouga_geometry3k}"
# SPLIT_NAME="AI4Math_MathVerse"
# SPLIT_NAME="AI4Math_MathVista"
# SPLIT_NAME="We_Math"
# SPLIT_NAME="AI4Math_MathVerse_vision_dependent"
# SPLIT_NAME="lscpku_LogicVista"
# SPLIT_NAME="MMMU_MMMU_Pro"
# SPLIT_NAME="NASPO_MMK12"


# =============================================================================
# Script execution - DO NOT MODIFY BELOW THIS LINE
# =============================================================================

echo "🚀 Starting dataset download..."
echo "Repository: $REPO_ID"
echo "Split: $SPLIT_NAME"
echo "Output directory: $OUTPUT_DIR"
echo "Auto unzip: $AUTO_UNZIP"
echo "----------------------------------------"

# Check if Python script exists
if [ ! -f "./naspo_eval/preprocess/prepare_data.py" ]; then
    echo "❌ Error: prepare_data.py not found in current directory"
    exit 1
fi

# Check if required packages are installed
python3 -c "import datasets, huggingface_hub" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Error: Required packages not installed"
    echo "Please run: pip install datasets huggingface_hub"
    exit 1
fi

# Build the command
CMD="python ./naspo_eval/preprocess/prepare_data.py --repo_id \"$REPO_ID\" --split_name \"$SPLIT_NAME\" --output_dir \"$OUTPUT_DIR\""

# Add auto_unzip flag if true
if [ "$AUTO_UNZIP" = true ]; then
    CMD="$CMD --auto_unzip"
fi

# Execute the command
echo "Executing: $CMD"
echo "----------------------------------------"
eval $CMD

# Check if command was successful
if [ $? -eq 0 ]; then
    echo "----------------------------------------"
    echo "✅ Dataset download completed successfully!"
    echo "📄 JSON: $OUTPUT_DIR/naspo/$SPLIT_NAME.json"
    echo "🖼️  Images: $OUTPUT_DIR/images/"
else
    echo "----------------------------------------"
    echo "❌ Dataset download failed!"
    exit 1
fi

# =============================================================================
# Utility functions
# =============================================================================

# Function to download all datasets
download_all_datasets() {
    echo "🔄 Downloading all datasets..."
    
    SPLITS=("NASPO_MMK12" "AI4Math_MathVerse" "AI4Math_MathVerse_vision_dependent"
            "AI4Math_MathVista" "hiyouga_geometry3k" "lscpku_LogicVista"
            "MMMU_MMMU_Pro" "We_Math")
    
    for split in "${SPLITS[@]}"; do
        echo ""
        echo "📦 Processing: $split"
        echo "----------------------------------------"
        
        CMD="python ./naspo_eval/preprocess/prepare_data.py --repo_id \"$REPO_ID\" --split_name \"$split\" --output_dir \"$OUTPUT_DIR\""
        
        if [ "$AUTO_UNZIP" = true ]; then
            CMD="$CMD --auto_unzip"
        fi
        
        eval $CMD
        
        if [ $? -ne 0 ]; then
            echo "❌ Failed to download $split"
        else
            echo "✅ Successfully downloaded $split"
        fi
    done
    
    echo ""
    echo "🎉 All datasets processing completed!"
}

# Function to list available splits
list_splits() {
    echo "📋 Available dataset splits:"
    python ./naspo_eval/preprocess/prepare_data.py --list_splits
}

# =============================================================================
# Usage instructions for NAS-PO evaluation
# =============================================================================

# To download all datasets:
# download_all_datasets

# To list available splits:
# list_splits
