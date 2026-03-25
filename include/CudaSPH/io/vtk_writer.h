#pragma once

#include <CudaSPH/common/types.h>
#include <string>
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace cudasph {

// Async VTU writer using memory-mapped files for fast I/O
// Based on VTUAsyncWriter pattern - writes VTU (XML VTK) format with binary appended data
class VTUAsyncWriter {
public:
    VTUAsyncWriter();
    ~VTUAsyncWriter();

    // Start the background writing thread
    void start();

    // Stop the background thread (waits for pending writes)
    void stop();

    // Submit particle data for async writing
    // Takes ownership of xyz data via move
    void submit(
        std::string path,
        std::vector<float>&& xyz  // Interleaved xyzxyzxyz...
    );

    // Submit with additional scalar field
    void submit(
        std::string path,
        std::vector<float>&& xyz,
        std::vector<float>&& velocities,  // Optional, can be empty
        std::vector<float>&& scalars,     // Optional scalar field (density, pressure, etc.)
        const std::string& scalarName = "density"
    );

    // Check if there are pending writes
    bool hasPendingWrites() const;

    // Wait for all pending writes to complete
    void flush();

private:
    struct Job {
        std::string path;
        std::vector<float> xyz;
        std::vector<float> velocities;
        std::vector<float> scalars;
        std::string scalarName;
    };

    std::thread m_thread;
    std::queue<Job> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::atomic<bool> m_running{false};

    void threadMain();
    void writeVTU(const Job& job);
};

// Convenience wrapper for frame-based output
class VTUFrameWriter {
public:
    VTUFrameWriter(const std::string& baseFilename);
    ~VTUFrameWriter();

    // Write a frame with positions only
    void writeFrame(const Vec3f* positions, size_t n_particles);

    // Write a frame with positions and velocities
    void writeFrame(const Vec3f* positions, const Vec3f* velocities, size_t n_particles);

    // Write a frame with positions, velocities, and a scalar field
    void writeFrame(
        const Vec3f* positions,
        const Vec3f* velocities,
        const float* scalars,
        const std::string& scalarName,
        size_t n_particles
    );

    // Write from double precision data (converts to float internally)
    void writeFrame(const Vec3d* positions, size_t n_particles);
    void writeFrame(const Vec3d* positions, const Vec3d* velocities, size_t n_particles);
    void writeFrame(
        const Vec3d* positions,
        const Vec3d* velocities,
        const double* scalars,
        const std::string& scalarName,
        size_t n_particles
    );

    // Get current frame number
    int frameNumber() const { return m_frame; }

    // Flush pending writes
    void flush() { m_writer.flush(); }

private:
    std::string generateFilename() const;

    VTUAsyncWriter m_writer;
    std::string m_baseFilename;
    int m_frame;
};

} // namespace cudasph
