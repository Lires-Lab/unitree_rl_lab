#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace go2 {
inline float read_alpha(const YAML::Node& cfg) {
    const float a = cfg["smoothing_alpha"] ? cfg["smoothing_alpha"].as<float>() : 1.f;
    if (!(a > 0 && a <= 1)) throw std::invalid_argument("smoothing_alpha must be in (0,1]");
    return a;
}

// Called once per inference, before the existing entry blend.
inline void smooth(std::vector<float>& q, const std::vector<float>& previous, float a) {
    if (a == 1) return;
    if (q.size() != previous.size()) throw std::invalid_argument("target size mismatch");
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = a*q[i] + (1-a)*previous[i];
        if (!std::isfinite(q[i])) throw std::runtime_error("invalid filtered target");
    }
}

using Clock = std::chrono::steady_clock;
inline double ms(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

struct PolicySample {
    unsigned id = 0;
    double period = 0, late = 0, obs = 0, inference = 0, process = 0, wait = 0, total = 0;
    long skipped = 0;
};
struct Row {
    double time = 0, period = 0, wait = 0, handoff = 0, age = -1;
    unsigned session = 0, busy = 0;
    long tick = -1;
    int zeros = -1, fault = 0;
    PolicySample policy;
};

// Single FSM producer, single background consumer. Never wait for disk on the FSM.
class Trace {
    std::array<Row,4096> rows{};
    std::atomic<unsigned> head{0}, tail{0}, dropped{0};
    std::atomic<bool> stop{false};
    std::ofstream file;
    std::thread writer;
    void drain() {
        while (true) {
            const bool finishing = stop.load();
            unsigned i = tail.load();
            const auto end = head.load();
            while (i != end) {
                const auto& r = rows[i % rows.size()];
                const auto& p = r.policy;
                file << r.time << ',' << r.session << ',' << r.period << ',' << r.wait << ','
                     << r.handoff << ',' << r.tick << ',' << r.zeros << ',' << r.fault << ','
                     << r.age << ',' << p.id << ',' << p.period << ',' << p.late << ','
                     << p.obs << ',' << p.inference << ',' << p.process << ',' << p.wait << ','
                     << p.total << ',' << p.skipped << ',' << r.busy << ',' << dropped.load() << '\n';
                tail.store(++i);
            }
            file.flush();
            if (!file) { std::cerr << "Go2 trace write failed\n"; return; }
            if (finishing) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
public:
    explicit Trace(float alpha) {
        const auto path = "go2_timing_" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".csv";
        file.open(path);
        if (!file) throw std::runtime_error("Cannot open " + path);
        file.precision(12);
        file << "time_s,session,fsm_ms,fsm_lock_ms,handoff_ms,tick,zero_count,fault,target_age_ms,"
                "policy_id,policy_ms,late_ms,observation_ms,inference_ms,action_ms,policy_lock_ms,"
                "total_ms,skipped,busy_total,dropped_rows\n";
        std::cerr << "Go2 timing: " << path << " alpha=" << alpha << '\n';
        writer = std::thread(&Trace::drain, this);
    }
    void push(const Row& row) {
        const auto i = head.load();
        if (i - tail.load() >= rows.size()) { ++dropped; return; }
        rows[i % rows.size()] = row;
        head.store(i + 1);
    }
    ~Trace() { stop = true; writer.join(); }
};
}
