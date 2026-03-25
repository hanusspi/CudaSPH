#include "VTKParser.h"
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cstring>

bool VTKParser::isBigEndian() {
    uint32_t test = 1;
    return *reinterpret_cast<uint8_t*>(&test) == 0;
}

void VTKParser::swapBytes(void* data, size_t size) {
    uint8_t* bytes = static_cast<uint8_t*>(data);
    for (size_t i = 0; i < size / 2; ++i) {
        std::swap(bytes[i], bytes[size - 1 - i]);
    }
}

float VTKParser::readBinaryFloat(std::ifstream& file, bool needsSwap) {
    float value;
    file.read(reinterpret_cast<char*>(&value), sizeof(float));
    if (needsSwap) {
        swapBytes(&value, sizeof(float));
    }
    return value;
}

double VTKParser::readBinaryDouble(std::ifstream& file, bool needsSwap) {
    double value;
    file.read(reinterpret_cast<char*>(&value), sizeof(double));
    if (needsSwap) {
        swapBytes(&value, sizeof(double));
    }
    return value;
}

uint32_t VTKParser::readBinaryUInt32(std::ifstream& file, bool needsSwap) {
    uint32_t value;
    file.read(reinterpret_cast<char*>(&value), sizeof(uint32_t));
    if (needsSwap) {
        swapBytes(&value, sizeof(uint32_t));
    }
    return value;
}

std::string VTKParser::trim(const std::string& str) {
    size_t first = str.find_first_not_of(' ');
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(' ');
    return str.substr(first, (last - first + 1));
}

std::vector<std::string> VTKParser::split(const std::string& str, char delimiter) {
    std::vector<std::string> tokens;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, delimiter)) {
        tokens.push_back(trim(token));
    }
    return tokens;
}

VTKParser::TriaMesh VTKParser::parseMeshVTK(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    TriaMesh mesh;
    std::string line;
    bool isBinary = false;
    bool needsByteSwap = false;
    size_t numPoints = 0;
    size_t numCells = 0;
    std::string pointsDataType = "float"; // Default to float for backward compatibility

    // Parse header
    while (std::getline(file, line)) {
        line = trim(line);

        if (line.find("BINARY") != std::string::npos) {
            isBinary = true;
            // VTK binary is big-endian by default
            needsByteSwap = !isBigEndian();
        }
        else if (line.find("POINTS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 2) {
                numPoints = std::stoul(tokens[1]);
                //std::cout << "Found " << numPoints << " points\n";
            }
            // Parse data type if specified (float or double)
            if (tokens.size() >= 3) {
                pointsDataType = tokens[2];
                //std::cout << "Points data type: " << pointsDataType << "\n";
            }
            break; // Points section starts next
        }
    }

    if (!isBinary) {
        throw std::runtime_error("Only binary VTK files are supported");
    }

    // Read vertices - BUFFERED READ for performance
    mesh.vertices.reserve(numPoints);
    if (pointsDataType == "double") {
        std::vector<double> vertBuffer(numPoints * 3);
        file.read(reinterpret_cast<char*>(vertBuffer.data()), vertBuffer.size() * sizeof(double));
        if (needsByteSwap) {
            for (auto& v : vertBuffer) swapBytes(&v, sizeof(double));
        }
        for (size_t i = 0; i < numPoints; ++i) {
            mesh.vertices.emplace_back(vertBuffer[i * 3], vertBuffer[i * 3 + 1], vertBuffer[i * 3 + 2]);
        }
    }
    else {
        // Default to float
        std::vector<float> vertBuffer(numPoints * 3);
        file.read(reinterpret_cast<char*>(vertBuffer.data()), vertBuffer.size() * sizeof(float));
        if (needsByteSwap) {
            for (auto& v : vertBuffer) swapBytes(&v, sizeof(float));
        }
        for (size_t i = 0; i < numPoints; ++i) {
            mesh.vertices.emplace_back(
                static_cast<double>(vertBuffer[i * 3]),
                static_cast<double>(vertBuffer[i * 3 + 1]),
                static_cast<double>(vertBuffer[i * 3 + 2])
            );
        }
    }

    // Continue reading header to find CELLS section
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.find("CELLS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 3) {
                numCells = std::stoul(tokens[1]);
                size_t totalCellData = std::stoul(tokens[2]);
                //std::cout << "Found " << numCells << " cells with " << totalCellData << " total data points\n";
            }
            break;
        }
    }

    // Read triangle indices
    mesh.triangles.reserve(numCells);
    //std::cout << "Reading triangles...\n";
    for (size_t i = 0; i < numCells; ++i) {
        uint32_t cellSize = readBinaryUInt32(file, needsByteSwap);
        if (cellSize == 3) { // Triangle
            uint32_t v0 = readBinaryUInt32(file, needsByteSwap);
            uint32_t v1 = readBinaryUInt32(file, needsByteSwap);
            uint32_t v2 = readBinaryUInt32(file, needsByteSwap);
            std::array<int, 3> triangle = { {static_cast<int>(v0),
                                             static_cast<int>(v1),
                                             static_cast<int>(v2)} };
            mesh.triangles.push_back(triangle);
        }
        else {
            // Skip non-triangle cells
            for (uint32_t j = 0; j < cellSize; ++j) {
                readBinaryUInt32(file, needsByteSwap);
            }
        }
    }

    file.close();

    //std::cout << "Mesh parsing complete:\n";
    //std::cout << "  Vertices: " << mesh.vertices.size() << "\n";
    //std::cout << "  Triangles: " << mesh.triangles.size() << "\n";

    return mesh;
}

VTKParser::ParticleData VTKParser::parseVTK(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    ParticleData data;
    std::string line;
    bool isBinary = false;
    bool needsByteSwap = false;
    size_t numPoints = 0;
    size_t numCells = 0;
    std::string pointsDataType = "float"; // Default to float for backward compatibility

    // Temporary storage for data in file order
    std::vector<Eigen::Vector3d> tempPositions;
    std::vector<double> tempDensities;
    std::vector<Eigen::Vector3d> tempVelocities;
    std::vector<uint32_t> particleIds;

    // Parse header
    while (std::getline(file, line)) {
        line = trim(line);

        if (line.find("BINARY") != std::string::npos) {
            isBinary = true;
            // VTK binary is big-endian by default
            needsByteSwap = !isBigEndian();
        }
        else if (line.find("POINTS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 2) {
                numPoints = std::stoul(tokens[1]);
                // std::cout << "Found " << numPoints << " points\n";
            }
            // Parse data type if specified (float or double)
            if (tokens.size() >= 3) {
                pointsDataType = tokens[2];
                // std::cout << "Points data type: " << pointsDataType << "\n";
            }
            break; // Points section starts next
        }
    }

    if (!isBinary) {
        throw std::runtime_error("Only binary VTK files are supported");
    }

    tempPositions.reserve(numPoints);

    // Read points (positions) - BUFFERED READ for performance
    if (pointsDataType == "double") {
        std::vector<double> posBuffer(numPoints * 3);
        file.read(reinterpret_cast<char*>(posBuffer.data()), posBuffer.size() * sizeof(double));
        if (needsByteSwap) {
            for (auto& v : posBuffer) swapBytes(&v, sizeof(double));
        }
        for (size_t i = 0; i < numPoints; ++i) {
            tempPositions.emplace_back(posBuffer[i * 3], posBuffer[i * 3 + 1], posBuffer[i * 3 + 2]);
        }
    }
    else {
        // Default to float
        std::vector<float> posBuffer(numPoints * 3);
        file.read(reinterpret_cast<char*>(posBuffer.data()), posBuffer.size() * sizeof(float));
        if (needsByteSwap) {
            for (auto& v : posBuffer) swapBytes(&v, sizeof(float));
        }
        for (size_t i = 0; i < numPoints; ++i) {
            tempPositions.emplace_back(
                static_cast<double>(posBuffer[i * 3]),
                static_cast<double>(posBuffer[i * 3 + 1]),
                static_cast<double>(posBuffer[i * 3 + 2])
            );
        }
    }

    // Continue reading header to find CELLS section
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.find("CELLS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 3) {
                numCells = std::stoul(tokens[1]);
                size_t totalCellData = std::stoul(tokens[2]);
                //std::cout << "Found " << numCells << " cells with " << totalCellData << " total data points\n";
            }
            break;
        }
    }

    // Skip cell data (for point clouds, usually just vertex cells)
    //std::cout << "Skipping cell data...\n";
    for (size_t i = 0; i < numCells; ++i) {
        uint32_t cellSize = readBinaryUInt32(file, needsByteSwap);
        // Skip the vertex indices (for vertex cells, this is just the point index)
        for (uint32_t j = 0; j < cellSize; ++j) {
            readBinaryUInt32(file, needsByteSwap);
        }
    }

    // Look for POINT_DATA section to read IDs
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.find("POINT_DATA") != std::string::npos) {
            //std::cout << "Found POINT_DATA section\n";
            break;
        }
    }

    // Look for SCALARS id section
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.find("SCALARS id") != std::string::npos) {
            //std::cout << "Found SCALARS id section\n";
            // Read the LOOKUP_TABLE line
            std::getline(file, line);

            // Read particle IDs
            particleIds.reserve(numPoints);
            for (size_t i = 0; i < numPoints; ++i) {
                uint32_t id = readBinaryUInt32(file, needsByteSwap);
                particleIds.push_back(id);
            }
            break;
        }
        else if (line.find("FIELD") != std::string::npos) {
            // If we hit FIELD before finding IDs, break and handle FIELD section
            break;
        }
    }

    // If no IDs were found, create sequential IDs
    if (particleIds.empty()) {
        particleIds.reserve(numPoints);
        for (size_t i = 0; i < numPoints; ++i) {
            particleIds.push_back(static_cast<uint32_t>(i));
        }
        //std::cout << "No IDs found, using sequential IDs\n";
    }

    // If we didn't break from ID reading, look for FIELD section
    if (line.find("FIELD") == std::string::npos) {
        while (std::getline(file, line)) {
            line = trim(line);
            if (line.find("FIELD") != std::string::npos) {
                break;
            }
        }
    }

    // Parse FIELD section for density and velocity
    if (line.find("FIELD") != std::string::npos) {
        auto tokens = split(line, ' ');
        if (tokens.size() >= 3) {
            size_t numFields = std::stoul(tokens[2]);
            //std::cout << "Found FIELD section with " << numFields << " fields\n";

            // Parse each field
            for (size_t field = 0; field < numFields; ++field) {
                // Skip any blank lines before field definition
                do {
                    if (file.eof()) {
                        std::cerr << "Reached end of file before reading field " << (field + 1) << std::endl;
                        break;
                    }

                    if (!std::getline(file, line)) {
                        std::cerr << "Failed to read field " << (field + 1) << " header line" << std::endl;
                        break;
                    }

                    line = trim(line);
                } while (line.empty() && !file.eof());

                if (file.eof() || line.empty()) {
                    std::cerr << "Could not find valid field definition for field " << (field + 1) << std::endl;
                    break;
                }

                auto fieldTokens = split(line, ' ');

                if (fieldTokens.size() >= 4) {
                    std::string fieldName = fieldTokens[0];
                    size_t components = std::stoul(fieldTokens[1]);
                    size_t numValues = std::stoul(fieldTokens[2]);
                    std::string dataType = fieldTokens[3];

                    //std::cout << "Reading field: " << fieldName << " (" << components
                    //    << " components, " << numValues << " values, type: " << dataType << ")\n";

                    if (fieldName == "density" && components == 1 && dataType == "float") {
                        // BUFFERED READ for density
                        std::vector<float> densBuffer(numValues);
                        file.read(reinterpret_cast<char*>(densBuffer.data()), numValues * sizeof(float));
                        if (file.fail()) {
                            std::cerr << "Error reading density data block" << std::endl;
                        } else {
                            if (needsByteSwap) {
                                for (auto& v : densBuffer) swapBytes(&v, sizeof(float));
                            }
                            tempDensities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                tempDensities.push_back(static_cast<double>(densBuffer[i]));
                            }
                        }
                    }
                    else if ((fieldName == "velocity" || fieldName == "velocities") && components == 3 && dataType == "float") {
                        // BUFFERED READ for velocity
                        std::vector<float> velBuffer(numValues * 3);
                        file.read(reinterpret_cast<char*>(velBuffer.data()), numValues * 3 * sizeof(float));
                        if (file.fail()) {
                            std::cerr << "Error reading velocity data block" << std::endl;
                        } else {
                            if (needsByteSwap) {
                                for (auto& v : velBuffer) swapBytes(&v, sizeof(float));
                            }
                            tempVelocities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                tempVelocities.emplace_back(
                                    static_cast<double>(velBuffer[i * 3]),
                                    static_cast<double>(velBuffer[i * 3 + 1]),
                                    static_cast<double>(velBuffer[i * 3 + 2])
                                );
                            }
                        }
                    }
                    else if (components == 3 && dataType == "float" && tempVelocities.empty()) {
                        // BUFFERED READ - Assume this is velocity data
                        std::vector<float> velBuffer(numValues * 3);
                        file.read(reinterpret_cast<char*>(velBuffer.data()), numValues * 3 * sizeof(float));
                        if (file.fail()) {
                            std::cerr << "Error reading " << fieldName << " data block" << std::endl;
                        } else {
                            if (needsByteSwap) {
                                for (auto& v : velBuffer) swapBytes(&v, sizeof(float));
                            }
                            tempVelocities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                tempVelocities.emplace_back(
                                    static_cast<double>(velBuffer[i * 3]),
                                    static_cast<double>(velBuffer[i * 3 + 1]),
                                    static_cast<double>(velBuffer[i * 3 + 2])
                                );
                            }
                        }
                    }
                    else {
                        // BUFFERED SKIP for unknown fields
                        size_t totalBytes = components * numValues;
                        if (dataType == "float") {
                            totalBytes *= sizeof(float);
                        } else if (dataType == "double") {
                            totalBytes *= sizeof(double);
                        } else {
                            totalBytes *= sizeof(float); // Default assumption
                        }
                        file.seekg(totalBytes, std::ios::cur);
                        if (file.fail()) {
                            std::cerr << "Error skipping field " << fieldName << std::endl;
                        }
                    }
                }
                else {
                    std::cerr << "Field line has insufficient tokens (expected 4, got " << fieldTokens.size() << ")" << std::endl;
                }
            }
        }
    }

    file.close();

    // Find the maximum ID to determine output array size
    uint32_t maxId = 0;
    if (!particleIds.empty()) {
        maxId = *std::max_element(particleIds.begin(), particleIds.end());
    }
    size_t outputSize = static_cast<size_t>(maxId + 1);

    // Initialize output arrays
    data.numParticles = outputSize;
    data.positions.resize(outputSize, Eigen::Vector3d::Zero());
    data.densities.resize(outputSize, 0.0);
    data.velocities.resize(outputSize, Eigen::Vector3d::Zero());

    // Reorganize data according to particle IDs
    for (size_t i = 0; i < particleIds.size(); ++i) {
        uint32_t id = particleIds[i];
        if (id < outputSize) {
            data.positions[id] = tempPositions[i];

            if (i < tempDensities.size()) {
                data.densities[id] = tempDensities[i];
            }

            if (i < tempVelocities.size()) {
                data.velocities[id] = tempVelocities[i];
            }
        }
    }

    //std::cout << "Parsing complete:\n";
    //std::cout << "  Positions: " << data.positions.size() << "\n";
    //std::cout << "  Densities: " << data.densities.size() << "\n";
    //std::cout << "  Velocities: " << data.velocities.size() << "\n";

    return data;
}

VTKParser::ParticleData VTKParser::parseVTKDebug(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }

    ParticleData data;
    std::string line;
    bool isBinary = false;
    bool needsByteSwap = false;
    size_t numPoints = 0;
    size_t numCells = 0;
    int lineCount = 0;
    std::string pointsDataType = "float"; // Default to float for backward compatibility

    //std::cout << "=== PARSING VTK FILE DEBUG ===" << std::endl;

    // Parse header - show every line
    while (std::getline(file, line)) {
        lineCount++;
        line = trim(line);
        //std::cout << "Line " << lineCount << ": '" << line << "'" << std::endl;

        if (line.find("BINARY") != std::string::npos) {
            isBinary = true;
            needsByteSwap = !isBigEndian();
            //std::cout << "  -> Found BINARY format, needsByteSwap: " << needsByteSwap << std::endl;
        }
        else if (line.find("POINTS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 2) {
                numPoints = std::stoul(tokens[1]);
                //std::cout << "  -> Found " << numPoints << " points" << std::endl;
            }
            // Parse data type if specified (float or double)
            if (tokens.size() >= 3) {
                pointsDataType = tokens[2];
                //std::cout << "  -> Points data type: " << pointsDataType << std::endl;
            }
            break;
        }
    }

    if (!isBinary) {
        throw std::runtime_error("Only binary VTK files are supported");
    }

    data.numParticles = numPoints;
    data.positions.reserve(numPoints);

    // Read first few positions for debugging
    //std::cout << "\n=== READING POSITIONS ===" << std::endl;
    for (size_t i = 0; i < numPoints; ++i) {
        double x, y, z;
        if (pointsDataType == "double") {
            x = readBinaryDouble(file, needsByteSwap);
            y = readBinaryDouble(file, needsByteSwap);
            z = readBinaryDouble(file, needsByteSwap);
        }
        else {
            // Default to float for backward compatibility
            x = static_cast<double>(readBinaryFloat(file, needsByteSwap));
            y = static_cast<double>(readBinaryFloat(file, needsByteSwap));
            z = static_cast<double>(readBinaryFloat(file, needsByteSwap));
        }
        data.positions.emplace_back(x, y, z);

        if (i < 5) {
            //std::cout << "Position " << i << ": (" << x << ", " << y << ", " << z << ")" << std::endl;
        }
    }

    // Continue reading header
    //std::cout << "\n=== LOOKING FOR CELLS ===" << std::endl;
    while (std::getline(file, line)) {
        lineCount++;
        line = trim(line);
        //std::cout << "Line " << lineCount << ": '" << line << "'" << std::endl;

        if (line.find("CELLS") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 3) {
                numCells = std::stoul(tokens[1]);
                size_t totalCellData = std::stoul(tokens[2]);
                //std::cout << "  -> Found " << numCells << " cells with " << totalCellData << " total data" << std::endl;
            }
            break;
        }
    }

    // Skip cell data
    //std::cout << "\n=== SKIPPING CELL DATA ===" << std::endl;
    std::streampos posBeforeCells = file.tellg();
    for (size_t i = 0; i < numCells; ++i) {
        uint32_t cellSize = readBinaryUInt32(file, needsByteSwap);
        if (i < 5) {
            //std::cout << "Cell " << i << " size: " << cellSize << std::endl;
        }
        for (uint32_t j = 0; j < cellSize; ++j) {
            uint32_t vertexIndex = readBinaryUInt32(file, needsByteSwap);
            if (i < 5 && j < 3) {
                //std::cout << "  Vertex " << j << ": " << vertexIndex << std::endl;
            }
        }
    }
    std::streampos posAfterCells = file.tellg();
    //std::cout << "Skipped " << (posAfterCells - posBeforeCells) << " bytes of cell data" << std::endl;

    // Look for additional sections
    //std::cout << "\n=== LOOKING FOR FIELD SECTION ===" << std::endl;
    while (std::getline(file, line)) {
        lineCount++;
        line = trim(line);
        //std::cout << "Line " << lineCount << ": '" << line << "'" << std::endl;

        if (line.find("FIELD") != std::string::npos) {
            auto tokens = split(line, ' ');
            if (tokens.size() >= 3) {
                size_t numFields = std::stoul(tokens[2]);
                //std::cout << "  -> Found FIELD section with " << numFields << " fields" << std::endl;

                for (size_t field = 0; field < numFields; ++field) {
                    //std::cout << "\n--- Processing field " << (field + 1) << " of " << numFields << " ---" << std::endl;

                    // Skip any blank lines before field definition
                    do {
                        if (file.eof()) {
                            //std::cout << "ERROR: Reached end of file before reading field " << (field + 1) << std::endl;
                            break;
                        }

                        if (!std::getline(file, line)) {
                            //std::cout << "ERROR: Failed to read field " << (field + 1) << " header line" << std::endl;
                            //std::cout << "File state - eof: " << file.eof() << ", fail: " << file.fail() << ", bad: " << file.bad() << std::endl;
                            break;
                        }

                        lineCount++;
                        line = trim(line);

                        if (line.empty()) {
                            //std::cout << "Line " << lineCount << ": [BLANK LINE - SKIPPING]" << std::endl;
                        }
                    } while (line.empty() && !file.eof());

                    if (file.eof() || line.empty()) {
                        //std::cout << "ERROR: Could not find valid field definition for field " << (field + 1) << std::endl;
                        break;
                    }

                    //std::cout << "Field line " << lineCount << ": '" << line << "'" << std::endl;

                    auto fieldTokens = split(line, ' ');
                    // std::cout << "Parsed " << fieldTokens.size() << " tokens: ";
                    for (const auto& token : fieldTokens) {
                        // std::cout << "'" << token << "' ";
                    }
                    //std::cout << std::endl;

                    if (fieldTokens.size() >= 4) {
                        std::string fieldName = fieldTokens[0];
                        size_t components = std::stoul(fieldTokens[1]);
                        size_t numValues = std::stoul(fieldTokens[2]);
                        std::string dataType = fieldTokens[3];

                        //std::cout << "  Field: " << fieldName
                        //    << ", Components: " << components
                        //    << ", Values: " << numValues
                        //    << ", Type: " << dataType << std::endl;

                        std::streampos posBeforeField = file.tellg();
                        //std::cout << "  File position before reading data: " << posBeforeField << std::endl;

                        if (fieldName == "density" && components == 1 && dataType == "float") {
                            //std::cout << "  -> Reading density data..." << std::endl;
                            data.densities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                float density = readBinaryFloat(file, needsByteSwap);
                                data.densities.push_back(static_cast<double>(density));
                                if (i < 5) {
                                    //std::cout << "    Density " << i << ": " << density << std::endl;
                                }

                                // Check for read errors
                                if (file.fail()) {
                                    //std::cout << "    ERROR: Failed to read density at particle " << i << std::endl;
                                    break;
                                }
                            }
                            //std::cout << "  -> Successfully read " << data.densities.size() << " density values" << std::endl;
                        }
                        else if (fieldName == "velocity" && components == 3 && dataType == "float") {
                            //std::cout << "  -> Reading velocity field: " << numValues << " particles" << std::endl;
                            //std::cout << "  -> Will read " << (numValues * 3) << " floats total" << std::endl;
                            data.velocities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                float vx = readBinaryFloat(file, needsByteSwap);
                                float vy = readBinaryFloat(file, needsByteSwap);
                                float vz = readBinaryFloat(file, needsByteSwap);
                                data.velocities.emplace_back(static_cast<double>(vx),
                                    static_cast<double>(vy),
                                    static_cast<double>(vz));
                                if (i < 5) {
                                    // std::cout << "    Velocity " << i << ": (" << vx << ", " << vy << ", " << vz << ")" << std::endl;
                                }

                                // Check for read errors
                                if (file.fail()) {
                                    // std::cout << "    ERROR: Failed to read velocity at particle " << i << std::endl;
                                    break;
                                }
                            }
                            //std::cout << "  -> Successfully read " << data.velocities.size() << " velocity vectors" << std::endl;
                        }
                        else if (components == 3 && dataType == "float" && data.velocities.empty()) {
                            //std::cout << "  -> Assuming field '" << fieldName << "' is velocity data (3 components)" << std::endl;
                            data.velocities.reserve(numValues);
                            for (size_t i = 0; i < numValues; ++i) {
                                float vx = readBinaryFloat(file, needsByteSwap);
                                float vy = readBinaryFloat(file, needsByteSwap);
                                float vz = readBinaryFloat(file, needsByteSwap);
                                data.velocities.emplace_back(static_cast<double>(vx),
                                    static_cast<double>(vy),
                                    static_cast<double>(vz));
                                if (i < 5) {
                                    //std::cout << "    " << fieldName << " " << i << ": (" << vx << ", " << vy << ", " << vz << ")" << std::endl;
                                }

                                // Check for read errors
                                if (file.fail()) {
                                    // std::cout << "    ERROR: Failed to read " << fieldName << " at particle " << i << std::endl;
                                    break;
                                }
                            }
                            //std::cout << "  -> Successfully read " << data.velocities.size() << " " << fieldName << " vectors" << std::endl;
                        }
                        else {
                            //std::cout << "  -> Skipping unknown field..." << std::endl;
                            // For multi-component fields, total floats = components * numValues
                            size_t totalFloats = components * numValues;
                            //std::cout << "  -> Will skip " << totalFloats << " " << dataType << " values" << std::endl;

                            // Read and skip the data immediately
                            for (size_t i = 0; i < totalFloats; ++i) {
                                if (dataType == "float") {
                                    readBinaryFloat(file, needsByteSwap);
                                }
                                else {
                                    // Skip double or other types
                                    file.seekg(sizeof(double), std::ios::cur);
                                }
                            }
                            //std::cout << "  -> Skipped " << totalFloats << " " << dataType << " values" << std::endl;
                        }

                        std::streampos posAfterField = file.tellg();
                        //std::cout << "  File position after reading data: " << posAfterField << std::endl;
                        //std::cout << "  Field used " << (posAfterField - posBeforeField) << " bytes" << std::endl;
                    }
                    else {
                        // std::cout << "ERROR: Field line has insufficient tokens (expected 4, got " << fieldTokens.size() << ")" << std::endl;
                    }
                }
            }
            break;
        }
    }

    file.close();

    // std::cout << "\n=== FINAL RESULTS ===" << std::endl;
    // std::cout << "Positions: " << data.positions.size() << std::endl;
    // std::cout << "Densities: " << data.densities.size() << std::endl;
    // std::cout << "Velocities: " << data.velocities.size() << std::endl;

    return data;
}