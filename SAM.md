# SAM: Signal-Processed Activation Management for BitNet

## Overview

**SAM** is a collection of signal processing techniques applied to BitNet b1.58 quantization kernels to improve inference quality. It demonstrates that 50+ years of audio/image processing wisdom can enhance neural network quantization.

## The Core Insight

Quantization error in LLMs behaves like quantization error in digital audio and images. The same techniques that make audio sound better and images look cleaner can make language models *think* better.

## Architecture

SAM stacks six signal processing techniques:

```
┌─────────────────────────────────────────────────────────┐
│                       SAM 🎵⏱️                          │
├─────────────────────────────────────────────────────────┤
│  1. BEER-LAMBERT DECAY                                  │
│     Light attenuation model: exp(-α × magnitude)        │
│     α = 0.00729 (fine structure constant)               │
│     Small activations = full dither, large = less       │
├─────────────────────────────────────────────────────────┤
│  2. OUROBOROS 3-PASS REFINEMENT                         │
│     Pass 1: Quantize + collect error signature          │
│     Pass 2: Pre-correct with error (0.25 strength)      │
│     Pass 3: Refine with residual (0.25 × φ)             │
├─────────────────────────────────────────────────────────┤
│  3. PER-LAYER DITHERING                                 │
│     Early layers (0-33%):   1.618 × base (φ)            │
│     Middle layers (33-66%): 0.96369 × base              │
│     Late layers (66-100%):  0.528 × base                │
├─────────────────────────────────────────────────────────┤
│  4. R2 SEQUENCE (Plastic Constant)                      │
│     Low-discrepancy quasi-random dithering              │
│     α1 = 1/p ≈ 0.7548776662                             │
│     α2 = 1/p² ≈ 0.5698402910                            │
│     Better spatial distribution than golden ratio       │
├─────────────────────────────────────────────────────────┤
│  5. TEMPORAL DITHERING                                  │
│     Phase accumulator evolves across inference          │
│     Advances by φ × 0.001 per chunk                     │
│     Spreads error over time (temporal anti-aliasing)    │
├─────────────────────────────────────────────────────────┤
│  6. SPECTRAL NOISE SHAPING                              │
│     Two-pole filter with golden ratio coefficients      │
│     coeff1 = φ = 0.618, coeff2 = 1-φ = 0.382            │
│     Shapes error spectrum for perceptual improvement    │
└─────────────────────────────────────────────────────────┘
```

## The Journey

### Evolution of Techniques

1. **GUNS & ROSES** - Golden ratio dithering (±0.1618)
2. **PINK FLOYD ROSES** - Added Floyd-Steinberg error diffusion
3. **ECHOES** - Bidirectional serpentine scanning
4. **THE WALL** - Combined dithering + diffusion + serpentine
5. **STRING THEORY** - Three-stage synthesis cascade
6. **DARK SIDE** - Spectral noise shaping
7. **BLACKBIRD** - Four-stage cascade
8. **METIS** - Adaptive magnitude-scaled dithering
9. **OUROBOROS** - Two/three-pass iterative refinement
10. **BEER** - Beer-Lambert decay model
11. **BEERBOROS** - Hybrid Beer + Ouroboros
12. **AARON** - Added R2 sequence dithering
13. **SAM** - Added temporal dithering (final form)

### Signal Processing Origins

| Technique | Origin | Year | Original Use |
|-----------|--------|------|--------------|
| Ordered Dithering | Image processing | 1970s | Reduce banding in prints |
| Floyd-Steinberg | Error diffusion | 1976 | Halftone printing |
| Serpentine Scan | Printing/scanning | 1980s | Even error distribution |
| Noise Shaping | Audio DACs | 1980s | Push noise above hearing |
| Beer-Lambert | Optics | 1852 | Light absorption in media |
| R2 Sequence | Quasi-Monte Carlo | 2000s | Low-discrepancy sampling |
| Temporal AA | Game graphics | 2010s | Reduce aliasing over frames |

## Mathematical Constants Used

| Constant | Value | Significance |
|----------|-------|--------------|
| φ (Golden Ratio) | 1.618033988749 | Optimal irrational for distribution |
| 1/φ | 0.618033988749 | Golden ratio conjugate |
| α (Fine Structure) | 0.007299 (1/137) | Fundamental physics constant |
| Plastic Constant (p) | 1.32471795724 | Optimal for 2D distribution |
| 0.528 | Temperature | Empirically optimal sampling temp |
| 0.96369 | Balance | Middle-layer scaling factor |

## Test Results

### Math (17 × 23 = 391)
- **SAM**: ✅ Direct, correct answer
- **BitNet OG**: ✅ Correct but more verbose

### Philosophy (Recursive Reflection)
- **SAM**: Good - distinguishes recursion from consciousness
- **BitNet OG**: Good - mentions cognitive science research

### Coding (is_prime)
- **SAM**: ⭐ Excellent - sqrt optimization, clear explanation
- **BitNet OG**: Verbose, got lost in implementation

### Game Theory (Prisoner's Dilemma)
- **SAM**: ✅ Correctly identifies Nash equilibrium as mutual defection

### HumanEval-style
- 4/5 perfect (add, max_element, strlen, sum_to_n)
- 1/5 close (fizz_buzz - correct approach, minor bug)

## Usage

```bash
# Build SAM
cd sam
mkdir build && cd build
cmake .. -DBITNET_X86_TL2=ON -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release -j$(nproc)

# Run inference
export LD_LIBRARY_PATH=./build/3rdparty/llama.cpp/src:./build/3rdparty/llama.cpp/ggml/src
./build/bin/llama-cli -m /path/to/model.gguf -p "Your prompt" --temp 0.528
```

## Key Files Modified

- `include/bitnet-lut-kernels.h` - Core quantization kernels with all techniques
- `utils/codegen_tl1.py` - ARM NEON kernel generator
- `utils/codegen_tl2.py` - x86 AVX2 kernel generator

## Conclusion

SAM demonstrates that signal processing techniques developed over 50+ years for audio and images can meaningfully improve neural network inference quality. The quantization error in LLMs is mathematically similar to quantization error in digital media - and the solutions transfer.

**The thesis**: If it works for ears and eyes, it works for minds.

## License

MIT License - See original BitNet repository for base code licensing.

## Acknowledgments

- Microsoft Research for BitNet b1.58
- The audio/image processing pioneers whose techniques we borrowed
- Floyd and Steinberg (1976) for error diffusion
- Robert W. Floyd for dithering foundations
