@echo off
setlocal

rem Set the build directory
set BUILD_DIR=build

rem Create build directory if it doesn't exist
if not exist %BUILD_DIR% (
    mkdir %BUILD_DIR%
)


rem Enter the build directory
pushd %BUILD_DIR%

rem Run CMake configuration
cmake ..

rem Build the project
cmake --build . --config Release

rem Return to the project root
popd

endlocal