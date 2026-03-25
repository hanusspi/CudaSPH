#include "VTUAsyncWriter.h"

#include <fstream>
#include <sstream>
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

namespace {

    // ----------------------------------------------------
    // Cross-platform mmap wrapper
    // ----------------------------------------------------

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
            throw std::runtime_error("CreateFile failed");

        LARGE_INTEGER s;
        s.QuadPart = size;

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

        if (!f.mapping)
            throw std::runtime_error("CreateFileMapping failed");

        f.data = MapViewOfFile(
            f.mapping,
            FILE_MAP_ALL_ACCESS,
            0,
            0,
            size
        );

        if (!f.data)
            throw std::runtime_error("MapViewOfFile failed");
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

} // anon namespace

// ----------------------------------------------------
// VTU Writer
// ----------------------------------------------------

VTUAsyncWriter::VTUAsyncWriter() {}

VTUAsyncWriter::~VTUAsyncWriter() {
    stop();
}

// ----------------------------------------------------

void VTUAsyncWriter::start() {

    if (m_running)
        return;

    m_running = true;

    m_thread = std::thread(&VTUAsyncWriter::threadMain, this);
}

// ----------------------------------------------------

void VTUAsyncWriter::stop() {

    if (!m_running)
        return;

    m_running = false;

    m_cv.notify_all();

    if (m_thread.joinable())
        m_thread.join();
}

// ----------------------------------------------------

void VTUAsyncWriter::submit(
    std::string path,
    std::vector<float>&& xyz
) {

    {
        std::lock_guard<std::mutex> lock(m_mutex);

        m_queue.push(Job{
            std::move(path),
            std::move(xyz)
            });
    }

    m_cv.notify_one();
}

// ----------------------------------------------------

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
            writeVTU(job.path, job.xyz);
        }
        catch (const std::exception& e) {
            std::cerr << "VTUAsyncWriter error: " << e.what() << std::endl;
        }
    }
}

// ----------------------------------------------------

void VTUAsyncWriter::writeVTU(
    const std::string& path,
    const std::vector<float>& xyz
) {

    const uint32_t n = uint32_t(xyz.size() / 3);

    const uint32_t pointsBytes = n * 3 * sizeof(float);
    const uint32_t connBytes = n * sizeof(int32_t);
    const uint32_t offsBytes = n * sizeof(int32_t);
    const uint32_t typeBytes = n * sizeof(uint8_t);

    const uint32_t header0 = pointsBytes;
    const uint32_t header1 = connBytes;
    const uint32_t header2 = offsBytes;
    const uint32_t header3 = typeBytes;

    uint32_t offset = 0;

    const uint32_t offPoints = offset; offset += 4 + header0;
    const uint32_t offConn = offset; offset += 4 + header1;
    const uint32_t offOffs = offset; offset += 4 + header2;
    const uint32_t offTypes = offset; offset += 4 + header3;

    std::ostringstream xml;

    xml <<
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
        "byte_order=\"LittleEndian\">\n"
        "<UnstructuredGrid>\n"
        "<Piece NumberOfPoints=\"" << n <<
        "\" NumberOfCells=\"" << n << "\">\n"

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

    const size_t fileSize =
        xmlStr.size() +
        4 + header0 +
        4 + header1 +
        4 + header2 +
        4 + header3 +
        sizeof("\n</AppendedData>\n</VTKFile>\n") - 1;

    MMapFile f = openMMap(path, fileSize);

    char* p = (char*)f.data;

    memcpy(p, xmlStr.data(), xmlStr.size());
    p += xmlStr.size();

    auto writeBlock = [&](const void* data, uint32_t bytes) {

        memcpy(p, &bytes, 4);
        p += 4;

        memcpy(p, data, bytes);
        p += bytes;
        };

    // Points
    writeBlock(xyz.data(), header0);

    // Connectivity
    {
        memcpy(p, &header1, 4);
        p += 4;

        int32_t* c = (int32_t*)p;

        for (uint32_t i = 0; i < n; i++)
            c[i] = static_cast<int32_t>(i);

        p += header1;
    }

    // Offsets
    {
        memcpy(p, &header2, 4);
        p += 4;

        int32_t* o = (int32_t*)p;

        for (uint32_t i = 0; i < n; i++)
            o[i] = static_cast<int32_t>(i + 1);

        p += header2;
    }

    // Types (VTK_VERTEX = 1)
    {
        memcpy(p, &header3, 4);
        p += 4;

        memset(p, 1, header3);
        p += header3;
    }

    memcpy(p,
        "\n</AppendedData>\n</VTKFile>\n",
        sizeof("\n</AppendedData>\n</VTKFile>\n") - 1);

    closeMMap(f);
}
