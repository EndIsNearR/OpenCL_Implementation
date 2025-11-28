/**
 * ISIC 2020 Dataset Image Preprocessing using OpenCL
 * 
 * This program converts RGB images from the ISIC 2020 Challenge Dataset
 * to grayscale using OpenCL parallel processing.
 * 
 * Author: PDC Assignment #03
 * Date: November 2025
 */

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>

#ifdef _WIN32
    #include <direct.h>
    #define mkdir(path, mode) _mkdir(path)
#endif

// Configuration constants
#define MAX_SOURCE_SIZE (0x100000)
#define MAX_PATH_LENGTH 512
#define MAX_FILES 20000

// Error handling macro
#define CHECK_CL_ERROR(err, msg) \
    if (err != CL_SUCCESS) { \
        fprintf(stderr, "OpenCL Error (%s): %d at %s:%d\n", msg, err, __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    }

// Statistics structure
typedef struct {
    int total_images;
    int processed_images;
    int failed_images;
    double total_time_seconds;
    double avg_time_per_image;
} ProcessingStats;

// Function prototypes
char* load_kernel_source(const char* filename, size_t* source_size);
void setup_opencl(cl_platform_id* platform, cl_device_id* device, 
                  cl_context* context, cl_command_queue* queue);
cl_program build_program(cl_context context, cl_device_id device, 
                         const char* kernel_source, size_t source_size);
void process_image(const char* input_path, const char* output_path,
                   cl_context context, cl_command_queue queue, 
                   cl_kernel kernel, int* success);
void get_file_list(const char* directory, char*** file_list, int* file_count);
void create_output_directory(const char* output_dir);
void print_device_info(cl_device_id device);
void print_statistics(ProcessingStats* stats);

int main(int argc, char** argv) {
    printf("=======================================================\n");
    printf("  ISIC 2020 Dataset - Grayscale Conversion (OpenCL)  \n");
    printf("=======================================================\n\n");
    
    // Configuration
    const char* input_dir = "ISIC_2020_Test_JPEG/ISIC_2020_Test_Input";
    const char* output_dir = "ISIC_2020_Grayscale_Output";
    const char* kernel_file = "grayscale_kernel.cl";
    
    // Allow command-line override
    if (argc >= 2) input_dir = argv[1];
    if (argc >= 3) output_dir = argv[2];
    if (argc >= 4) kernel_file = argv[3];
    
    printf("Configuration:\n");
    printf("  Input Directory:  %s\n", input_dir);
    printf("  Output Directory: %s\n", output_dir);
    printf("  Kernel File:      %s\n\n", kernel_file);
    
    // Create output directory
    create_output_directory(output_dir);
    
    // Initialize statistics
    ProcessingStats stats = {0};
    
    // Setup OpenCL
    printf("Setting up OpenCL...\n");
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    
    setup_opencl(&platform, &device, &context, &queue);
    print_device_info(device);
    
    // Load and compile kernel
    printf("\nLoading kernel from: %s\n", kernel_file);
    size_t kernel_source_size;
    char* kernel_source = load_kernel_source(kernel_file, &kernel_source_size);
    
    cl_program program = build_program(context, device, kernel_source, kernel_source_size);
    free(kernel_source);
    
    cl_int err;
    cl_kernel kernel = clCreateKernel(program, "rgb_to_grayscale", &err);
    CHECK_CL_ERROR(err, "Failed to create kernel");
    
    printf("Kernel compiled successfully!\n\n");
    
    // Get list of input files
    printf("Scanning input directory...\n");
    char** file_list = NULL;
    int file_count = 0;
    get_file_list(input_dir, &file_list, &file_count);
    
    printf("Found %d JPEG files\n\n", file_count);
    stats.total_images = file_count;
    
    // Process images
    printf("Processing images...\n");
    printf("----------------------------------------\n");
    
    clock_t start_time = clock();
    
    for (int i = 0; i < file_count; i++) {
        char input_path[MAX_PATH_LENGTH];
        char output_path[MAX_PATH_LENGTH];
        
        snprintf(input_path, MAX_PATH_LENGTH, "%s/%s", input_dir, file_list[i]);
        snprintf(output_path, MAX_PATH_LENGTH, "%s/%s", output_dir, file_list[i]);
        
        // Skip if output already exists
        FILE* check = fopen(output_path, "rb");
        if (check) {
            fclose(check);
            stats.processed_images++;
            if ((i + 1) % 50 == 0) {
                printf("Progress: %d/%d (%.1f%%) - Skipping existing...\r", 
                       i + 1, file_count, (float)(i + 1) * 100.0 / file_count);
                fflush(stdout);
            }
            free(file_list[i]);
            continue;
        }
        
        int success = 0;
        process_image(input_path, output_path, context, queue, kernel, &success);
        
        if (success) {
            stats.processed_images++;
        } else {
            stats.failed_images++;
        }
        
        // Print progress every 50 images
        if ((i + 1) % 50 == 0 || i == file_count - 1) {
            printf("Progress: %d/%d (%.1f%%) - Success: %d, Failed: %d\r", 
                   i + 1, file_count, 
                   (float)(i + 1) * 100.0 / file_count,
                   stats.processed_images,
                   stats.failed_images);
            fflush(stdout);
        }
        
        free(file_list[i]);
    }
    
    clock_t end_time = clock();
    stats.total_time_seconds = (double)(end_time - start_time) / CLOCKS_PER_SEC;
    stats.avg_time_per_image = stats.total_time_seconds / stats.processed_images;
    
    free(file_list);
    
    // Print final statistics
    printf("\n");
    printf("========================================\n");
    printf("        Processing Complete!            \n");
    printf("========================================\n");
    print_statistics(&stats);
    
    // Cleanup
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    // Note: clReleaseDevice is only in OpenCL 1.2+, skip for compatibility
    // clReleaseDevice(device);
    
    printf("\nOutput saved to: %s\n", output_dir);
    printf("\nProgram completed successfully!\n");
    
    return 0;
}

/**
 * Load OpenCL kernel source from file
 */
char* load_kernel_source(const char* filename, size_t* source_size) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "Error: Failed to load kernel file: %s\n", filename);
        exit(EXIT_FAILURE);
    }
    
    char* source = (char*)malloc(MAX_SOURCE_SIZE);
    *source_size = fread(source, 1, MAX_SOURCE_SIZE, fp);
    fclose(fp);
    
    return source;
}

/**
 * Setup OpenCL platform, device, context, and command queue
 */
void setup_opencl(cl_platform_id* platform, cl_device_id* device,
                  cl_context* context, cl_command_queue* queue) {
    cl_int err;
    
    // Get platform
    err = clGetPlatformIDs(1, platform, NULL);
    CHECK_CL_ERROR(err, "Failed to get platform ID");
    
    // Get device (prefer GPU, fallback to CPU)
    err = clGetDeviceIDs(*platform, CL_DEVICE_TYPE_GPU, 1, device, NULL);
    if (err != CL_SUCCESS) {
        printf("GPU not found, using CPU...\n");
        err = clGetDeviceIDs(*platform, CL_DEVICE_TYPE_CPU, 1, device, NULL);
        CHECK_CL_ERROR(err, "Failed to get device ID");
    }
    
    // Create context
    *context = clCreateContext(NULL, 1, device, NULL, NULL, &err);
    CHECK_CL_ERROR(err, "Failed to create context");
    
    // Create command queue
    *queue = clCreateCommandQueue(*context, *device, 0, &err);
    CHECK_CL_ERROR(err, "Failed to create command queue");
}

/**
 * Build OpenCL program from source
 */
cl_program build_program(cl_context context, cl_device_id device,
                         const char* kernel_source, size_t source_size) {
    cl_int err;
    
    cl_program program = clCreateProgramWithSource(context, 1,
                                                   (const char**)&kernel_source,
                                                   &source_size, &err);
    CHECK_CL_ERROR(err, "Failed to create program");
    
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                             0, NULL, &log_size);
        char* log = (char*)malloc(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                             log_size, log, NULL);
        fprintf(stderr, "Build Error:\n%s\n", log);
        free(log);
        exit(EXIT_FAILURE);
    }
    
    return program;
}

/**
 * Process a single image: load, convert to grayscale, save
 */
void process_image(const char* input_path, const char* output_path,
                   cl_context context, cl_command_queue queue,
                   cl_kernel kernel, int* success) {
    *success = 0;
    
    // Load image
    int width, height, channels;
    unsigned char* img_data = stbi_load(input_path, &width, &height, &channels, 3);
    
    if (!img_data) {
        fprintf(stderr, "Warning: Failed to load image: %s\n", input_path);
        return;
    }
    
    // Check for reasonable image dimensions (prevent out-of-memory)
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) {
        fprintf(stderr, "Warning: Invalid image dimensions %dx%d: %s\n", width, height, input_path);
        stbi_image_free(img_data);
        return;
    }
    
    // Ensure we have RGB data
    if (channels != 3) {
        printf("Warning: Image has %d channels, expected 3: %s\n", channels, input_path);
    }
    channels = 3;  // Force 3 channels
    
    // Allocate output buffer
    size_t input_size = width * height * channels;
    size_t output_size = width * height;
    
    // Check if image is too large for available memory (>500MB)
    if (input_size > 500 * 1024 * 1024) {
        fprintf(stderr, "Warning: Image too large (%zu MB): %s\n", input_size / (1024*1024), input_path);
        stbi_image_free(img_data);
        return;
    }
    
    unsigned char* output_data = (unsigned char*)malloc(output_size);
    if (!output_data) {
        fprintf(stderr, "Error: Failed to allocate output buffer for %s\n", input_path);
        stbi_image_free(img_data);
        return;
    }
    
    // Create OpenCL buffers
    cl_int err;
    cl_mem input_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                         input_size, img_data, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Error: Failed to create input buffer for %s (code: %d, size: %zu MB)\n", 
                input_path, err, input_size / (1024*1024));
        stbi_image_free(img_data);
        free(output_data);
        return;
    }
    
    cl_mem output_buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                          output_size, NULL, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Error: Failed to create output buffer for %s\n", input_path);
        clReleaseMemObject(input_buffer);
        stbi_image_free(img_data);
        free(output_data);
        return;
    }
    
    // Set kernel arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &input_buffer);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &output_buffer);
    err |= clSetKernelArg(kernel, 2, sizeof(int), &width);
    err |= clSetKernelArg(kernel, 3, sizeof(int), &height);
    err |= clSetKernelArg(kernel, 4, sizeof(int), &channels);
    
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Error: Failed to set kernel arguments for %s\n", input_path);
        clReleaseMemObject(input_buffer);
        clReleaseMemObject(output_buffer);
        stbi_image_free(img_data);
        free(output_data);
        return;
    }
    
    // Execute kernel - use larger work groups for better GPU utilization
    size_t global_work_size[2] = {(size_t)width, (size_t)height};
    size_t local_work_size[2] = {16, 16};  // 256 threads per work-group
    
    // Adjust global size to be multiple of local size
    global_work_size[0] = ((width + local_work_size[0] - 1) / local_work_size[0]) * local_work_size[0];
    global_work_size[1] = ((height + local_work_size[1] - 1) / local_work_size[1]) * local_work_size[1];
    
    err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_work_size,
                                 local_work_size, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Error: Failed to execute kernel for %s (code: %d)\n", input_path, err);
        clReleaseMemObject(input_buffer);
        clReleaseMemObject(output_buffer);
        stbi_image_free(img_data);
        free(output_data);
        return;
    }
    
    // Read result (blocking - ensures kernel completes)
    err = clEnqueueReadBuffer(queue, output_buffer, CL_TRUE, 0,
                              output_size, output_data, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Error: Failed to read output buffer for %s\n", input_path);
        clReleaseMemObject(input_buffer);
        clReleaseMemObject(output_buffer);
        stbi_image_free(img_data);
        free(output_data);
        return;
    }
    
    // Save grayscale image (quality 75 for faster processing while maintaining good quality)
    int write_success = stbi_write_jpg(output_path, width, height, 1, output_data, 75);
    
    if (write_success) {
        *success = 1;
    } else {
        fprintf(stderr, "Warning: Failed to save image: %s\n", output_path);
    }
    
    // Cleanup
    clReleaseMemObject(input_buffer);
    clReleaseMemObject(output_buffer);
    stbi_image_free(img_data);
    free(output_data);
}

/**
 * Get list of JPEG files from directory
 */
void get_file_list(const char* directory, char*** file_list, int* file_count) {
    DIR* dir = opendir(directory);
    if (!dir) {
        fprintf(stderr, "Error: Cannot open directory: %s\n", directory);
        exit(EXIT_FAILURE);
    }
    
    *file_list = (char**)malloc(MAX_FILES * sizeof(char*));
    *file_count = 0;
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL && *file_count < MAX_FILES) {
        char* ext = strrchr(entry->d_name, '.');
        if (ext && (strcmp(ext, ".jpg") == 0 || strcmp(ext, ".JPG") == 0 ||
                    strcmp(ext, ".jpeg") == 0 || strcmp(ext, ".JPEG") == 0)) {
            (*file_list)[*file_count] = (char*)malloc(strlen(entry->d_name) + 1);
            strcpy((*file_list)[*file_count], entry->d_name);
            (*file_count)++;
        }
    }
    
    closedir(dir);
}

/**
 * Create output directory if it doesn't exist
 */
void create_output_directory(const char* output_dir) {
    struct stat st = {0};
    if (stat(output_dir, &st) == -1) {
        if (mkdir(output_dir, 0755) != 0) {
            fprintf(stderr, "Warning: Could not create directory: %s\n", output_dir);
        } else {
            printf("Created output directory: %s\n", output_dir);
        }
    }
}

/**
 * Print OpenCL device information
 */
void print_device_info(cl_device_id device) {
    char device_name[128];
    char device_vendor[128];
    cl_ulong global_mem_size;
    cl_ulong local_mem_size;
    cl_uint max_compute_units;
    
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL);
    clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(device_vendor), device_vendor, NULL);
    clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem_size), &global_mem_size, NULL);
    clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem_size), &local_mem_size, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(max_compute_units), &max_compute_units, NULL);
    
    printf("\nOpenCL Device Information:\n");
    printf("  Device Name:           %s\n", device_name);
    printf("  Device Vendor:         %s\n", device_vendor);
    printf("  Global Memory:         %.2f MB\n", global_mem_size / (1024.0 * 1024.0));
    printf("  Local Memory:          %.2f KB\n", local_mem_size / 1024.0);
    printf("  Max Compute Units:     %u\n", max_compute_units);
}

/**
 * Print processing statistics
 */
void print_statistics(ProcessingStats* stats) {
    printf("\nProcessing Statistics:\n");
    printf("  Total Images:          %d\n", stats->total_images);
    printf("  Successfully Processed: %d\n", stats->processed_images);
    printf("  Failed:                %d\n", stats->failed_images);
    printf("  Success Rate:          %.2f%%\n", 
           (float)stats->processed_images * 100.0 / stats->total_images);
    printf("  Total Time:            %.2f seconds\n", stats->total_time_seconds);
    printf("  Average Time/Image:    %.4f seconds\n", stats->avg_time_per_image);
    printf("  Images per Second:     %.2f\n", 
           stats->processed_images / stats->total_time_seconds);
}
