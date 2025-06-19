#!/bin/bash
set -e
cd build
echo "Cleaning intermediate build files, but leaving compiled binaries in place..."
echo "Removing object files, static libraries, shared libraries, and executables..."
rm -f *.o *.a *.so *.out *.exe
echo "Removing dependency directories..."
rm -rf _deps
echo "Removing CMake cache and configuration files..."
rm -f CMakeCache.txt Makefile cmake_install.cmake
echo "Removing CMake generated directories..."
rm -rf CMakeFiles
cd ..

echo "Cleaning complete."