//
// Created by Azza Baatout on 23.07.25.
//
#include "VertexExtractor.h"
#include <iostream>

int main() {
    VertexExtractor extractor;

    std::string h5Path = "src/face-reconstruction/data/model2019_bfm.h5";

    if (!extractor.loadH5Data(h5Path)) {
        std::cerr << "Failed to load H5 data from: " << h5Path << std::endl;
        return -1;
    }

    std::cout << "Loaded H5 data successfully!" << std::endl;
    std::cout << "Number of vertices: " << extractor.getNumVertices() << std::endl;
    std::cout << "Number of shape components: " << extractor.getNumShapeComponents() << std::endl;
    std::cout << "Number of expression components: " << extractor.getNumExprComponents() << std::endl;

    // Save mean face
    extractor.saveMeanFace("mean_face.ply");
    std::cout << "Saved mean_face.ply" << std::endl;

    // Generate and apply shape modifications (equivalent to first section of notebook)
    auto shapeCoeffs = extractor.generateRandomShapeCoeffs(20, 2.0);
    extractor.saveModifiedShapeFace("modified_face.ply", shapeCoeffs);
    std::cout << "Saved modified_face.ply" << std::endl;

    // Save neutral face (equivalent to second section of notebook)
    extractor.saveMeanFace("neutral_face.ply");
    std::cout << "Saved neutral_face.ply" << std::endl;

    // Generate and apply expression modifications
    auto exprCoeffs = extractor.generateRandomExprCoeffs(5, 1.5);
    extractor.saveExpressionFace("expression_face.ply", exprCoeffs);
    std::cout << "Saved expression_face.ply" << std::endl;

    std::cout << "All PLY files have been generated successfully!" << std::endl;

    return 0;
}