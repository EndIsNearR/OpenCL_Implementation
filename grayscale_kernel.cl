/**
 * OpenCL Kernel for RGB to Grayscale Conversion
 * 
 * This kernel converts RGB color images to grayscale using the
 * luminance method (weighted average of RGB channels).
 * 
 * Formula: Gray = 0.299*R + 0.587*G + 0.114*B
 * 
 * This formula accounts for human eye sensitivity:
 * - Green channel has highest weight (0.587) as eyes are most sensitive to green
 * - Red channel has moderate weight (0.299)
 * - Blue channel has lowest weight (0.114)
 */

__kernel void rgb_to_grayscale(
    __global const unsigned char* input,   // Input RGB image buffer
    __global unsigned char* output,         // Output grayscale image buffer
    const int width,                        // Image width in pixels
    const int height,                       // Image height in pixels
    const int channels                      // Number of channels (3 for RGB)
)
{
    // Get global work item ID (represents pixel index)
    int x = get_global_id(0);  // Column index
    int y = get_global_id(1);  // Row index
    
    // Check bounds to prevent out-of-bounds access
    if (x >= width || y >= height) {
        return;
    }
    
    // Calculate pixel index in 1D arrays
    int idx = y * width + x;
    int rgb_idx = idx * channels;  // Index in RGB array (3 bytes per pixel)
    
    // Read RGB values from input buffer
    unsigned char r = input[rgb_idx];
    unsigned char g = input[rgb_idx + 1];
    unsigned char b = input[rgb_idx + 2];
    
    // Apply luminance formula for grayscale conversion
    // Using fixed-point arithmetic for better performance
    // Multiply by 1000 to maintain precision, then divide
    unsigned int gray = (299 * r + 587 * g + 114 * b) / 1000;
    
    // Clamp value to valid range [0, 255]
    gray = min(gray, (unsigned int)255);
    
    // Write grayscale value to output buffer
    output[idx] = (unsigned char)gray;
}


/**
 * Alternative kernel: Simple average method
 * Gray = (R + G + B) / 3
 * Simpler but less accurate for human perception
 */
__kernel void rgb_to_grayscale_average(
    __global const unsigned char* input,
    __global unsigned char* output,
    const int width,
    const int height,
    const int channels
)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    
    if (x >= width || y >= height) {
        return;
    }
    
    int idx = y * width + x;
    int rgb_idx = idx * channels;
    
    unsigned char r = input[rgb_idx];
    unsigned char g = input[rgb_idx + 1];
    unsigned char b = input[rgb_idx + 2];
    
    unsigned char gray = (r + g + b) / 3;
    
    output[idx] = gray;
}
