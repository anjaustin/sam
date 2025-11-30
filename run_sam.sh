#!/bin/bash

# SAM - Signal-Processed Activation Management for BitNet
# Usage: ./run_sam.sh "Your prompt here"
#        ./run_sam.sh -i  (interactive mode)

MODEL="/home/ztflynn/dr.dedroid/models/bitnet-b1.58-2B-4T.gguf"
SAM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LD_LIBRARY_PATH="$SAM_DIR/build/3rdparty/llama.cpp/src:$SAM_DIR/build/3rdparty/llama.cpp/ggml/src"

# Default parameters (tuned for SAM)
TEMP=0.528
REPEAT_PENALTY=1.3
CTX=2048
TOKENS=256

if [ "$1" == "-i" ] || [ "$1" == "--interactive" ]; then
    # Interactive/conversation mode
    "$SAM_DIR/build/bin/llama-cli" \
        -m "$MODEL" \
        --temp $TEMP \
        --repeat-penalty $REPEAT_PENALTY \
        -c $CTX \
        --conversation \
        -i
elif [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    echo "SAM - Signal-Processed Activation Management for BitNet"
    echo ""
    echo "Usage:"
    echo "  ./run_sam.sh \"Your prompt here\"     Run with a prompt"
    echo "  ./run_sam.sh -i                       Interactive mode"
    echo "  ./run_sam.sh -h                       Show this help"
    echo ""
    echo "Examples:"
    echo "  ./run_sam.sh \"What is 17 * 23?\""
    echo "  ./run_sam.sh \"Write a Python function to check if a number is prime.\""
    echo "  ./run_sam.sh \"Is recursive reflection a feature of awareness?\""
elif [ -n "$1" ]; then
    # Single prompt mode with chat template
    PROMPT="<|im_start|>user
$1<|im_end|>
<|im_start|>assistant
"
    "$SAM_DIR/build/bin/llama-cli" \
        -m "$MODEL" \
        -p "$PROMPT" \
        --temp $TEMP \
        --repeat-penalty $REPEAT_PENALTY \
        -c $CTX \
        -n $TOKENS \
        --no-display-prompt \
        -b 1 \
        2>/dev/null
else
    echo "SAM - Signal-Processed Activation Management for BitNet"
    echo "Run with -h for help"
fi
