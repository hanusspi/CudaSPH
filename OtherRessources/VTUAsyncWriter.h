#pragma once

#include <string>
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

class VTUAsyncWriter {
public:

    VTUAsyncWriter();
    ~VTUAsyncWriter();

    void start();
    void stop();

    void submit(
        std::string path,
        std::vector<float>&& xyz   // xyzxyzxyz
    );

private:

    struct Job {
        std::string path;
        std::vector<float> xyz;
    };

    std::thread m_thread;
    std::queue<Job> m_queue;

    std::mutex m_mutex;
    std::condition_variable m_cv;

    std::atomic<bool> m_running{ false };

    void threadMain();

    void writeVTU(
        const std::string& path,
        const std::vector<float>& xyz
    );
};
