#pragma once
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <fstream>
#include <array>



class VTKParser {
public:
    struct TriaMesh
    {
        std::vector<Eigen::Vector3d> vertices;
        std::vector<std::array<int, 3>> triangles;
    };

    struct ParticleData {
        std::vector<Eigen::Vector3d> positions;
        std::vector<double> densities;
        std::vector<Eigen::Vector3d> velocities;
        size_t numParticles;
    };

    ParticleData parseVTK(const std::string& filename);
    ParticleData parseVTKDebug(const std::string& filename); // Debug version with detailed output
    TriaMesh parseMeshVTK(const std::string& filename);

private:
    bool isBigEndian();
    void swapBytes(void* data, size_t size);
    float readBinaryFloat(std::ifstream& file, bool needsSwap);
    double readBinaryDouble(std::ifstream& file, bool needsSwap);
    uint32_t readBinaryUInt32(std::ifstream& file, bool needsSwap);
    std::string trim(const std::string& str);
    std::vector<std::string> split(const std::string& str, char delimiter);
};