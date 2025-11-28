# OpenCL Image Preprocessing - ISIC 2020 Dataset

Parallel image processing system using OpenCL for converting RGB dermoscopic images to grayscale format. Developed for PDC Assignment #03.

## Overview

This project demonstrates GPU-accelerated image processing using OpenCL to convert 10,982 RGB images from the ISIC 2020 Challenge Dataset to grayscale format using parallel computing.

## Features

- ✅ **GPU Acceleration**: Utilizes OpenCL for parallel processing on NVIDIA/AMD/Intel GPUs
- ✅ **Batch Processing**: Handles 10,982 images efficiently with progress tracking
- ✅ **Industry Standard**: ITU-R BT.601 luminance formula (0.299R + 0.587G + 0.114B)
- ✅ **Robust Error Handling**: Memory safety checks and graceful failure recovery
- ✅ **Cross-Platform**: Works on Windows, Linux, and macOS

## Requirements

- **OpenCL SDK** (NVIDIA CUDA, Intel OpenCL, or AMD APP SDK)
- **C Compiler** (GCC, MinGW, or MSVC)
- **CMake** 3.10+ (optional, for build)
- **ISIC 2020 Dataset** (download separately)

## Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/EndIsNearR/OpenCL_Implementation.git
cd OpenCL_Implementation
```

### 2. Build
```bash
mkdir build && cd build
cmake ..
cmake --build .
```

### 3. Run
```bash
./image_processor
```

## Project Structure

```
.
├── image_processor.c           # Host program (C)
├── grayscale_kernel.cl         # OpenCL kernel
├── stb_image.h                 # Image loading library
├── stb_image_write.h           # Image saving library
├── CMakeLists.txt              # Build configuration
├── Assignment03_Brief_Report.docx  # Documentation report
└── sample_images/              # Sample conversions
    ├── original/               # Original RGB images
    └── grayscale/              # Converted grayscale images
```

## Algorithm

**Grayscale Conversion Formula:**
```
Gray = 0.299 × R + 0.587 × G + 0.114 × B
```

Uses ITU-R BT.601 standard for perceptually accurate luminance conversion based on human eye sensitivity.

## Performance

- **Device**: NVIDIA RTX 4050 Laptop GPU (20 compute units)
- **Throughput**: ~40-50 images/second
- **Total Time**: ~4-5 minutes for 10,982 images
- **Success Rate**: 100% (10,982/10,982 processed)

## Sample Results

The repository includes 5 sample image pairs demonstrating the grayscale conversion:
- ISIC_4467804.jpg
- ISIC_7979665.jpg
- ISIC_8008539.jpg
- ISIC_8482659.jpg
- ISIC_9049820.jpg

## Implementation Details

### Host Program
- **Language**: C (C99 standard)
- **OpenCL Setup**: Platform/device discovery, context creation, command queue
- **Memory Management**: Dynamic buffer allocation per image
- **Error Handling**: Comprehensive checks with detailed error messages

### OpenCL Kernel
- **Execution Model**: 2D parallel (width × height threads)
- **Work Groups**: 16×16 threads per group (256 threads)
- **Memory Access**: Coalesced reads for optimal bandwidth
- **Bounds Checking**: Prevents out-of-range access

## Building from Source

### Windows (MinGW)
```bash
mkdir build && cd build
cmake .. -G "MinGW Makefiles"
cmake --build .
```

### Linux/macOS
```bash
mkdir build && cd build
cmake ..
make
```

## Dataset

**ISIC 2020 Challenge Dataset** - International Skin Imaging Collaboration
- Total Images: 10,982 dermoscopic images
- Format: JPEG (RGB color)
- Purpose: Skin lesion analysis for melanoma detection
- Download: [ISIC Archive](https://challenge2020.isic-archive.com/)

Place dataset in: `ISIC_2020_Test_JPEG/ISIC_2020_Test_Input/`

## Output

Grayscale images are saved to: `ISIC_2020_Grayscale_Output/`
- Format: JPEG
- Quality: 75
- Channels: 1 (grayscale)

## Troubleshooting

**OpenCL not found:**
- Install NVIDIA CUDA Toolkit, Intel OpenCL Runtime, or AMD APP SDK
- Ensure OpenCL.lib and headers are in system path

**GPU not detected:**
- Update GPU drivers
- Check OpenCL device compatibility: `clinfo`

**Out of memory:**
- Program limits images to 500MB each
- Large images automatically skipped with warning

## License

This project uses public domain libraries:
- **STB Image Libraries** by Sean Barrett (Public Domain)

## Author

**Assignment**: PDC (Parallel and Distributed Computing) Assignment #03  
**Institution**: FAST National University  
**Date**: November 2025

## References

- [OpenCL Specification](https://www.khronos.org/opencl/)
- [ITU-R BT.601 Standard](https://www.itu.int/rec/R-REC-BT.601/)
- [ISIC Archive](https://www.isic-archive.com/)
- [STB Libraries](https://github.com/nothings/stb)

## Contributing

This is an academic project. For issues or questions, please open an issue on GitHub.

---

**Repository**: https://github.com/EndIsNearR/OpenCL_Implementation
