#include <CudaSPH/config/config.h>
#include <CudaSPH/grid/grid_transfer.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <algorithm>

#ifdef _WIN32
#include <windows.h>
#include <commdlg.h>
#include <shobjidl.h>
#endif

namespace cudasph {

using json = nlohmann::json;

std::optional<TestConfig> loadTestConfig(const std::string& json_path)
{
    std::ifstream file(json_path);
    if (!file.is_open()) {
        std::cerr << "Failed to open config file: " << json_path << std::endl;
        return std::nullopt;
    }

    try {
        json j = json::parse(file);
        TestConfig config;

        if (j.contains("geometry_path")) {
            config.geometry_path = j["geometry_path"].get<std::string>();
        } else {
            std::cerr << "Config missing required field: geometry_path" << std::endl;
            return std::nullopt;
        }

        if (j.contains("output_path")) {
            config.output_path = j["output_path"].get<std::string>();
        } else {
            config.output_path = "output";  // Default
        }

        if (j.contains("n_tests")) {
            config.n_tests = j["n_tests"].get<int>();
        }

        // SDF generation settings
        if (j.contains("sdf_resolution")) {
            auto& arr = j["sdf_resolution"];
            config.sdf_resolution[0] = arr[0].get<int>();
            config.sdf_resolution[1] = arr[1].get<int>();
            config.sdf_resolution[2] = arr[2].get<int>();
        }

        if (j.contains("sdf_invert")) {
            config.sdf_invert = j["sdf_invert"].get<bool>();
        }

        return config;
    } catch (const json::exception& e) {
        std::cerr << "JSON parse error: " << e.what() << std::endl;
        return std::nullopt;
    }
}

std::optional<SimConfig> loadSimConfig(const std::string& json_path)
{
    std::ifstream file(json_path);
    if (!file.is_open()) {
        std::cerr << "Failed to open config file: " << json_path << std::endl;
        return std::nullopt;
    }

    try {
        json j = json::parse(file);
        SimConfig config;

        if (j.contains("geometry_path")) {
            config.geometry_path = j["geometry_path"].get<std::string>();
        }
        // geometry_path is optional for main sim (can run without boundary)

        // Water block dimensions
        if (j.contains("water_block_min")) {
            auto& arr = j["water_block_min"];
            config.water_block_min = Vec3d(
                arr[0].get<double>(),
                arr[1].get<double>(),
                arr[2].get<double>()
            );
        }

        if (j.contains("water_block_max")) {
            auto& arr = j["water_block_max"];
            config.water_block_max = Vec3d(
                arr[0].get<double>(),
                arr[1].get<double>(),
                arr[2].get<double>()
            );
        }

        // Simulation parameters
        if (j.contains("particle_radius")) {
            config.particle_radius = j["particle_radius"].get<double>();
        }

        if (j.contains("dt")) {
            config.dt = j["dt"].get<double>();
        }

        if (j.contains("rest_density")) {
            config.rest_density = j["rest_density"].get<double>();
        }

        if (j.contains("gravity")) {
            config.gravity = j["gravity"].get<double>();
        }

        if (j.contains("n_steps")) {
            config.n_steps = j["n_steps"].get<int>();
        }

        if (j.contains("output_interval")) {
            config.output_interval = j["output_interval"].get<int>();
        }

        if (j.contains("output_prefix")) {
            config.output_prefix = j["output_prefix"].get<std::string>();
        }

        // SDF generation settings
        if (j.contains("sdf_resolution")) {
            auto& arr = j["sdf_resolution"];
            config.sdf_resolution[0] = arr[0].get<int>();
            config.sdf_resolution[1] = arr[1].get<int>();
            config.sdf_resolution[2] = arr[2].get<int>();
        }

        if (j.contains("sdf_invert")) {
            config.sdf_invert = j["sdf_invert"].get<bool>();
        }

        // Volume map settings
        if (j.contains("smoothing_length")) {
            config.smoothing_length = j["smoothing_length"].get<double>();
        }

        if (j.contains("generate_volume_map")) {
            config.generate_volume_map = j["generate_volume_map"].get<bool>();
        }

        return config;
    } catch (const json::exception& e) {
        std::cerr << "JSON parse error: " << e.what() << std::endl;
        return std::nullopt;
    }
}

#ifdef _WIN32
std::string openConfigFileDialog(const std::string& title)
{
    // Initialize COM for file dialog
    HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    if (FAILED(hr)) {
        return "";
    }

    IFileOpenDialog* pFileOpen = nullptr;
    hr = CoCreateInstance(CLSID_FileOpenDialog, NULL, CLSCTX_ALL,
                          IID_IFileOpenDialog, reinterpret_cast<void**>(&pFileOpen));

    std::string result;

    if (SUCCEEDED(hr)) {
        // Set file types filter
        COMDLG_FILTERSPEC fileTypes[] = {
            { L"JSON Config Files", L"*.json" },
            { L"All Files", L"*.*" }
        };
        pFileOpen->SetFileTypes(2, fileTypes);
        pFileOpen->SetFileTypeIndex(1);

        // Set title
        std::wstring wtitle(title.begin(), title.end());
        pFileOpen->SetTitle(wtitle.c_str());

        // Show the dialog
        hr = pFileOpen->Show(NULL);

        if (SUCCEEDED(hr)) {
            IShellItem* pItem;
            hr = pFileOpen->GetResult(&pItem);
            if (SUCCEEDED(hr)) {
                PWSTR pszFilePath;
                hr = pItem->GetDisplayName(SIGDN_FILESYSPATH, &pszFilePath);
                if (SUCCEEDED(hr)) {
                    // Convert wide string to narrow string
                    int size = WideCharToMultiByte(CP_UTF8, 0, pszFilePath, -1, NULL, 0, NULL, NULL);
                    result.resize(size - 1);
                    WideCharToMultiByte(CP_UTF8, 0, pszFilePath, -1, &result[0], size, NULL, NULL);
                    CoTaskMemFree(pszFilePath);
                }
                pItem->Release();
            }
        }
        pFileOpen->Release();
    }

    CoUninitialize();
    return result;
}
#else
// Non-Windows stub - returns empty string (would need platform-specific implementation)
std::string openConfigFileDialog(const std::string& title)
{
    std::cerr << "File dialog not implemented for this platform" << std::endl;
    std::cerr << "Please provide config file path as command line argument" << std::endl;
    return "";
}
#endif

// Helper to get file extension (lowercase)
static std::string getFileExtension(const std::string& filename)
{
    size_t pos = filename.find_last_of('.');
    if (pos == std::string::npos) return "";
    std::string ext = filename.substr(pos);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

bool loadGridFromConfig(GridTransfer& transfer, const TestConfig& config)
{
    std::string ext = getFileExtension(config.geometry_path);

    if (ext == ".obj") {
        std::array<unsigned int, 3> resolution = {
            static_cast<unsigned int>(config.sdf_resolution[0]),
            static_cast<unsigned int>(config.sdf_resolution[1]),
            static_cast<unsigned int>(config.sdf_resolution[2])
        };
        return transfer.loadFromOBJ(config.geometry_path, resolution, config.sdf_invert);
    } else {
        return transfer.loadFromFile(config.geometry_path);
    }
}

bool loadGridFromConfig(GridTransfer& transfer, const SimConfig& config)
{
    std::string ext = getFileExtension(config.geometry_path);

    if (ext == ".obj") {
        std::array<unsigned int, 3> resolution = {
            static_cast<unsigned int>(config.sdf_resolution[0]),
            static_cast<unsigned int>(config.sdf_resolution[1]),
            static_cast<unsigned int>(config.sdf_resolution[2])
        };
        // Pass smoothing_length (0 if volume map disabled) and rest_density
        double smoothing = config.generate_volume_map ? config.smoothing_length : 0.0;
        return transfer.loadFromOBJ(config.geometry_path, resolution, config.sdf_invert,
                                     smoothing, config.rest_density);
    } else {
        return transfer.loadFromFile(config.geometry_path);
    }
}

} // namespace cudasph
