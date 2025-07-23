This is only for testing purposes: 

g++ -std=c++17 -I src/face-reconstruction -I/opt/homebrew/include src/basel-shapes-expressions/example_usage.cpp src/basel-shapes-expressions/VertexExtractor.cpp -L/opt/homebrew/lib -lhdf5 -lhdf5_cpp -o example_usage

./example_usage