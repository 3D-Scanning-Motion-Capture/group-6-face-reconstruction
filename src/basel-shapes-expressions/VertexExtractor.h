#ifndef VERTEX_EXTRACTOR_H
#define VERTEX_EXTRACTOR_H

#include <vector>
#include <string>
#include <cstddef>

class VertexExtractor {
private:
    std::vector<double> meanShape;
    std::vector<std::vector<double>> basisShape;
    std::vector<double> varShape;
    std::vector<double> meanExpr;
    std::vector<std::vector<double>> basisExpr;
    std::vector<double> varExpr;
    std::vector<std::vector<int>> faces;
    
    size_t nShapeComponents;
    size_t nExprComponents;
    size_t nVertices;

public:
    VertexExtractor();
    ~VertexExtractor();
    
    bool loadH5Data(const std::string& h5Path);
    
    void writePly(const std::string& filename, 
                  const std::vector<std::vector<double>>& vertices, 
                  const std::vector<std::vector<int>>& faces) const;
    
    std::vector<std::vector<double>> reshapeVertices(const std::vector<double>& flatVertices) const;
    
    void saveMeanFace(const std::string& filename) const;
    
    void saveModifiedShapeFace(const std::string& filename, 
                               const std::vector<double>& shapeCoeffs) const;
    
    void saveExpressionFace(const std::string& filename, 
                            const std::vector<double>& exprCoeffs) const;
    
    std::vector<double> generateRandomShapeCoeffs(int numComponents, double multiplier = 2.0) const;
    
    std::vector<double> generateRandomExprCoeffs(int numComponents, double multiplier = 1.5) const;
    
    std::vector<double> applyShapeModification(const std::vector<double>& shapeCoeffs) const;
    
    std::vector<double> applyExpressionModification(const std::vector<double>& exprCoeffs) const;
    
    size_t getNumVertices() const { return nVertices; }
    size_t getNumShapeComponents() const { return nShapeComponents; }
    size_t getNumExprComponents() const { return nExprComponents; }
};

#endif // VERTEX_EXTRACTOR_H