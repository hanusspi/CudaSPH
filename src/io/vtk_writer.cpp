#include <CudaSPH/io/vtk_writer.h>

#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <cstring>
#include <cstdint>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace cudasph {

namespace {

// Cross-platform mmap wrapper
struct MMapFile {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
#else
    int fd = -1;
#endif
    void* data = nullptr;
    size_t size = 0;
};

MMapFile openMMap(const std::string& path, size_t size) {
    MMapFile f;
    f.size = size;

#ifdef _WIN32
    f.file = CreateFileA(
        path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        0,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );

    if (f.file == INVALID_HANDLE_VALUE)
        throw std::runtime_error("CreateFile failed: " + path);

    LARGE_INTEGER s;
    s.QuadPart = static_cast<LONGLONG>(size);

    SetFilePointerEx(f.file, s, nullptr, FILE_BEGIN);
    SetEndOfFile(f.file);

    f.mapping = CreateFileMappingA(
        f.file,
        nullptr,
        PAGE_READWRITE,
        0,
        0,
        nullptr
    );

    if (!f.mapping) {
        CloseHandle(f.file);
        throw std::runtime_error("CreateFileMapping failed");
    }

    f.data = MapViewOfFile(
        f.mapping,
        FILE_MAP_ALL_ACCESS,
        0,
        0,
        size
    );

    if (!f.data) {
        CloseHandle(f.mapping);
        CloseHandle(f.file);
        throw std::runtime_error("MapViewOfFile failed");
    }
#else
    f.fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);

    if (f.fd == -1)
        throw std::runtime_error("open failed: " + path);

    if (ftruncate(f.fd, size) == -1) {
        close(f.fd);
        throw std::runtime_error("ftruncate failed");
    }

    f.data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, f.fd, 0);

    if (f.data == MAP_FAILED) {
        close(f.fd);
        throw std::runtime_error("mmap failed");
    }
#endif

    return f;
}

void closeMMap(MMapFile& f) {
#ifdef _WIN32
    if (f.data)
        UnmapViewOfFile(f.data);
    if (f.mapping)
        CloseHandle(f.mapping);
    if (f.file != INVALID_HANDLE_VALUE)
        CloseHandle(f.file);
#else
    if (f.data && f.data != MAP_FAILED)
        munmap(f.data, f.size);
    if (f.fd != -1)
        close(f.fd);
#endif
}

} // anonymous namespace

// ----------------------------------------------------
// VTUAsyncWriter
// ----------------------------------------------------

VTUAsyncWriter::VTUAsyncWriter() {}

VTUAsyncWriter::~VTUAsyncWriter() {
    stop();
}

void VTUAsyncWriter::start() {
    if (m_running)
        return;

    m_running = true;
    m_thread = std::thread(&VTUAsyncWriter::threadMain, this);
}

void VTUAsyncWriter::stop() {
    if (!m_running)
        return;

    m_running = false;
    m_cv.notify_all();

    if (m_thread.joinable())
        m_thread.join();
}

void VTUAsyncWriter::submit(
    std::string path,
    std::vector<float>&& xyz
) {
    submit(std::move(path), std::move(xyz), {}, {}, "");
}

void VTUAsyncWriter::submit(
    std::string path,
    std::vector<float>&& xyz,
    std::vector<float>&& velocities,
    std::vector<float>&& scalars,
    const std::string& scalarName
) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_queue.push(Job{
            std::move(path),
            std::move(xyz),
            std::move(velocities),
            std::move(scalars),
            scalarName
        });
    }
    m_cv.notify_one();
}

bool VTUAsyncWriter::hasPendingWrites() const {
    return !m_queue.empty();
}

void VTUAsyncWriter::flush() {
    while (hasPendingWrites()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void VTUAsyncWriter::threadMain() {
    while (m_running || !m_queue.empty()) {
        Job job;

        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_cv.wait(lock, [&] {
                return !m_queue.empty() || !m_running;
            });

            if (m_queue.empty())
                continue;

            job = std::move(m_queue.front());
            m_queue.pop();
        }

        try {
            writeVTU(job);
        } catch (const std::exception& e) {
            std::cerr << "VTUAsyncWriter error: " << e.what() << std::endl;
        }
    }
}

void VTUAsyncWriter::writeVTU(const Job& job) {
    const uint32_t n = static_cast<uint32_t>(job.xyz.size() / 3);

    const bool hasVelocities = !job.velocities.empty();
    const bool hasScalars = !job.scalars.empty();

    // Calculate sizes for binary data blocks
    const uint32_t pointsBytes = n * 3 * sizeof(float);
    const uint32_t connBytes = n * sizeof(int32_t);
    const uint32_t offsBytes = n * sizeof(int32_t);
    const uint32_t typeBytes = n * sizeof(uint8_t);
    const uint32_t velocityBytes = hasVelocities ? n * 3 * sizeof(float) : 0;
    const uint32_t scalarBytes = hasScalars ? n * sizeof(float) : 0;

    // Calculate offsets for appended data
    uint32_t offset = 0;
    const uint32_t offPoints = offset; offset += 4 + pointsBytes;
    const uint32_t offConn = offset; offset += 4 + connBytes;
    const uint32_t offOffs = offset; offset += 4 + offsBytes;
    const uint32_t offTypes = offset; offset += 4 + typeBytes;
    const uint32_t offVelocity = offset;
    if (hasVelocities) offset += 4 + velocityBytes;
    const uint32_t offScalar = offset;
    if (hasScalars) offset += 4 + scalarBytes;

    // Build XML header
    std::ostringstream xml;
    xml <<
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
        "byte_order=\"LittleEndian\">\n"
        "<UnstructuredGrid>\n"
        "<Piece NumberOfPoints=\"" << n <<
        "\" NumberOfCells=\"" << n << "\">\n";

    // Point data (velocities, scalars)
    if (hasVelocities || hasScalars) {
        xml << "<PointData";
        if (hasVelocities) xml << " Vectors=\"velocity\"";
        if (hasScalars) xml << " Scalars=\"" << job.scalarName << "\"";
        xml << ">\n";

        if (hasVelocities) {
            xml << "<DataArray type=\"Float32\" Name=\"velocity\" "
                   "NumberOfComponents=\"3\" format=\"appended\" offset=\""
                << offVelocity << "\"/>\n";
        }

        if (hasScalars) {
            xml << "<DataArray type=\"Float32\" Name=\"" << job.scalarName
                << "\" format=\"appended\" offset=\"" << offScalar << "\"/>\n";
        }

        xml << "</PointData>\n";
    }

    xml <<
        "<Points>\n"
        "<DataArray type=\"Float32\" NumberOfComponents=\"3\" "
        "format=\"appended\" offset=\"" << offPoints << "\"/>\n"
        "</Points>\n"

        "<Cells>\n"
        "<DataArray type=\"Int32\" Name=\"connectivity\" "
        "format=\"appended\" offset=\"" << offConn << "\"/>\n"
        "<DataArray type=\"Int32\" Name=\"offsets\" "
        "format=\"appended\" offset=\"" << offOffs << "\"/>\n"
        "<DataArray type=\"UInt8\" Name=\"types\" "
        "format=\"appended\" offset=\"" << offTypes << "\"/>\n"
        "</Cells>\n"

        "</Piece>\n"
        "</UnstructuredGrid>\n"
        "<AppendedData encoding=\"raw\">_";

    std::string xmlStr = xml.str();
    const char* footer = "\n</AppendedData>\n</VTKFile>\n";
    const size_t footerLen = strlen(footer);

    // Calculate total file size
    const size_t fileSize =
        xmlStr.size() +
        4 + pointsBytes +
        4 + connBytes +
        4 + offsBytes +
        4 + typeBytes +
        (hasVelocities ? 4 + velocityBytes : 0) +
        (hasScalars ? 4 + scalarBytes : 0) +
        footerLen;

    // Memory-map the file
    MMapFile f = openMMap(job.path, fileSize);
    char* p = static_cast<char*>(f.data);

    // Write XML header
    memcpy(p, xmlStr.data(), xmlStr.size());
    p += xmlStr.size();

    // Helper to write a binary data block
    auto writeBlock = [&](const void* data, uint32_t bytes) {
        memcpy(p, &bytes, 4);
        p += 4;
        memcpy(p, data, bytes);
        p += bytes;
    };

    // Points
    writeBlock(job.xyz.data(), pointsBytes);

    // Connectivity (each point is its own cell)
    {
        memcpy(p, &connBytes, 4);
        p += 4;
        int32_t* c = reinterpret_cast<int32_t*>(p);
        for (uint32_t i = 0; i < n; i++)
            c[i] = static_cast<int32_t>(i);
        p += connBytes;
    }

    // Offsets
    {
        memcpy(p, &offsBytes, 4);
        p += 4;
        int32_t* o = reinterpret_cast<int32_t*>(p);
        for (uint32_t i = 0; i < n; i++)
            o[i] = static_cast<int32_t>(i + 1);
        p += offsBytes;
    }

    // Types (VTK_VERTEX = 1)
    {
        memcpy(p, &typeBytes, 4);
        p += 4;
        memset(p, 1, typeBytes);
        p += typeBytes;
    }

    // Velocities
    if (hasVelocities) {
        writeBlock(job.velocities.data(), velocityBytes);
    }

    // Scalars
    if (hasScalars) {
        writeBlock(job.scalars.data(), scalarBytes);
    }

    // Footer
    memcpy(p, footer, footerLen);

    closeMMap(f);
}

// ----------------------------------------------------
// VTUFrameWriter
// ----------------------------------------------------

VTUFrameWriter::VTUFrameWriter(const std::string& baseFilename)
    : m_baseFilename(baseFilename)
    , m_frame(0)
{
    m_writer.start();
}

VTUFrameWriter::~VTUFrameWriter() {
    m_writer.stop();
}

std::string VTUFrameWriter::generateFilename() const {
    std::ostringstream oss;
    oss << m_baseFilename << "_" << std::setfill('0') << std::setw(6) << m_frame << ".vtu";
    return oss.str();
}

void VTUFrameWriter::writeFrame(const Vec3f* positions, size_t n_particles) {
    std::vector<float> xyz(n_particles * 3);
    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = positions[i].x;
        xyz[i * 3 + 1] = positions[i].y;
        xyz[i * 3 + 2] = positions[i].z;
    }

    m_writer.submit(generateFilename(), std::move(xyz));
    m_frame++;
}

void VTUFrameWriter::writeFrame(const Vec3f* positions, const Vec3f* velocities, size_t n_particles) {
    std::vector<float> xyz(n_particles * 3);
    std::vector<float> vel(n_particles * 3);

    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = positions[i].x;
        xyz[i * 3 + 1] = positions[i].y;
        xyz[i * 3 + 2] = positions[i].z;
        vel[i * 3 + 0] = velocities[i].x;
        vel[i * 3 + 1] = velocities[i].y;
        vel[i * 3 + 2] = velocities[i].z;
    }

    m_writer.submit(generateFilename(), std::move(xyz), std::move(vel), {}, "");
    m_frame++;
}

void VTUFrameWriter::writeFrame(
    const Vec3f* positions,
    const Vec3f* velocities,
    const float* scalars,
    const std::string& scalarName,
    size_t n_particles
) {
    std::vector<float> xyz(n_particles * 3);
    std::vector<float> vel(velocities ? n_particles * 3 : 0);
    std::vector<float> sc(scalars ? n_particles : 0);

    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = positions[i].x;
        xyz[i * 3 + 1] = positions[i].y;
        xyz[i * 3 + 2] = positions[i].z;

        if (velocities) {
            vel[i * 3 + 0] = velocities[i].x;
            vel[i * 3 + 1] = velocities[i].y;
            vel[i * 3 + 2] = velocities[i].z;
        }

        if (scalars) {
            sc[i] = scalars[i];
        }
    }

    m_writer.submit(generateFilename(), std::move(xyz), std::move(vel), std::move(sc), scalarName);
    m_frame++;
}

// Double precision overloads (convert to float)
void VTUFrameWriter::writeFrame(const Vec3d* positions, size_t n_particles) {
    std::vector<float> xyz(n_particles * 3);
    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = static_cast<float>(positions[i].x);
        xyz[i * 3 + 1] = static_cast<float>(positions[i].y);
        xyz[i * 3 + 2] = static_cast<float>(positions[i].z);
    }

    m_writer.submit(generateFilename(), std::move(xyz));
    m_frame++;
}

void VTUFrameWriter::writeFrame(const Vec3d* positions, const Vec3d* velocities, size_t n_particles) {
    std::vector<float> xyz(n_particles * 3);
    std::vector<float> vel(n_particles * 3);

    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = static_cast<float>(positions[i].x);
        xyz[i * 3 + 1] = static_cast<float>(positions[i].y);
        xyz[i * 3 + 2] = static_cast<float>(positions[i].z);
        vel[i * 3 + 0] = static_cast<float>(velocities[i].x);
        vel[i * 3 + 1] = static_cast<float>(velocities[i].y);
        vel[i * 3 + 2] = static_cast<float>(velocities[i].z);
    }

    m_writer.submit(generateFilename(), std::move(xyz), std::move(vel), {}, "");
    m_frame++;
}

void VTUFrameWriter::writeFrame(
    const Vec3d* positions,
    const Vec3d* velocities,
    const double* scalars,
    const std::string& scalarName,
    size_t n_particles
) {
    std::vector<float> xyz(n_particles * 3);
    std::vector<float> vel(velocities ? n_particles * 3 : 0);
    std::vector<float> sc(scalars ? n_particles : 0);

    for (size_t i = 0; i < n_particles; ++i) {
        xyz[i * 3 + 0] = static_cast<float>(positions[i].x);
        xyz[i * 3 + 1] = static_cast<float>(positions[i].y);
        xyz[i * 3 + 2] = static_cast<float>(positions[i].z);

        if (velocities) {
            vel[i * 3 + 0] = static_cast<float>(velocities[i].x);
            vel[i * 3 + 1] = static_cast<float>(velocities[i].y);
            vel[i * 3 + 2] = static_cast<float>(velocities[i].z);
        }

        if (scalars) {
            sc[i] = static_cast<float>(scalars[i]);
        }
    }

    m_writer.submit(generateFilename(), std::move(xyz), std::move(vel), std::move(sc), scalarName);
    m_frame++;
}

} // namespace cudasph
