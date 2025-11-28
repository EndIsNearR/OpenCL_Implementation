cmake_minimum_required(VERSION 3.10)
project(ISIC_Grayscale_Converter C)

set(CMAKE_C_STANDARD 99)

# Find OpenCL
find_package(OpenCL REQUIRED)
if(OpenCL_FOUND)
    message(STATUS "OpenCL found")
    message(STATUS "OpenCL include: ${OpenCL_INCLUDE_DIRS}")
    message(STATUS "OpenCL library: ${OpenCL_LIBRARIES}")
else()
    message(FATAL_ERROR "OpenCL not found!")
endif()

# Add executable
add_executable(image_processor image_processor.c)

# Link OpenCL
target_include_directories(image_processor PRIVATE ${OpenCL_INCLUDE_DIRS})
target_link_libraries(image_processor ${OpenCL_LIBRARIES})

# For Windows, you might need to add math library
if(UNIX)
    target_link_libraries(image_processor m)
endif()

# Copy kernel file to build directory
configure_file(${CMAKE_SOURCE_DIR}/grayscale_kernel.cl 
               ${CMAKE_BINARY_DIR}/grayscale_kernel.cl COPYONLY)

# Installation
install(TARGETS image_processor DESTINATION bin)
install(FILES grayscale_kernel.cl DESTINATION bin)
