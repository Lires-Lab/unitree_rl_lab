// Read-only Go2 telemetry on loopback. This program never publishes motor commands.
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>

#include <Eigen/Geometry>

#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }

struct Snapshot {
    std::array<float, 12> measured{}, target{}, kp{}, kd{};
    std::array<float, 3> linear_world{}, angular_body{}, joystick_request{};
    std::array<float, 4> orientation{};
    Clock::time_point state_time{}, command_time{}, motion_time{};
    bool has_state = false, has_command = false, has_motion = false;
};
}

int main(int argc, char** argv) {
    try {
        int domain = 0;
        double rate = 50.0, duration = 0.0;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--help") {
                std::cout << "Read-only loopback subscriber: go2_joint_logger [--domain 0] [--rate 50] [--duration 0]\n";
                return 0;
            }
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + option);
            const std::string value = argv[++i];
            if (option == "--domain") domain = std::stoi(value);
            else if (option == "--rate") rate = std::stod(value);
            else if (option == "--duration") duration = std::stod(value);
            else throw std::runtime_error("Unknown option: " + option);
        }
        if (domain < 0 || domain > 232 || !std::isfinite(rate) || rate <= 0 || rate > 1000
            || !std::isfinite(duration) || duration < 0)
            throw std::runtime_error("Invalid domain, rate (0 < rate <= 1000), or duration (>= 0).");

        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        unitree::robot::ChannelFactory::Instance()->Init(domain, "lo");
        Snapshot latest;
        std::mutex mutex;
        unitree::common::UnitreeJoystick joystick;
        unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_> states("rt/lowstate");
        unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowCmd_> commands("rt/lowcmd");
        unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_> motion("rt/sportmodestate");
        states.InitChannel([&](const void* message) {
            const auto& state = *static_cast<const unitree_go::msg::dds_::LowState_*>(message);
            std::lock_guard<std::mutex> lock(mutex);
            for (int i = 0; i < 12; ++i) latest.measured[i] = state.motor_state()[i].q();
            latest.angular_body = state.imu_state().gyroscope();
            latest.orientation = state.imu_state().quaternion();
            // Use the same axis decoding and filter as go2_ctrl, at the logger's receive cadence.
            unitree::common::REMOTE_DATA_RX remote{};
            std::memcpy(&remote, state.wireless_remote().data(), sizeof(remote));
            joystick.extract(remote);
            latest.joystick_request = {joystick.ly(), -joystick.lx(), -joystick.rx()};
            latest.state_time = Clock::now();
            latest.has_state = true;
        }, 1);
        commands.InitChannel([&](const void* message) {
            const auto& command = *static_cast<const unitree_go::msg::dds_::LowCmd_*>(message);
            std::lock_guard<std::mutex> lock(mutex);
            for (int i = 0; i < 12; ++i) {
                latest.target[i] = command.motor_cmd()[i].q();
                latest.kp[i] = command.motor_cmd()[i].kp();
                latest.kd[i] = command.motor_cmd()[i].kd();
            }
            latest.command_time = Clock::now();
            latest.has_command = true;
        }, 1);
        motion.InitChannel([&](const void* message) {
            const auto& state = *static_cast<const unitree_go::msg::dds_::SportModeState_*>(message);
            std::lock_guard<std::mutex> lock(mutex);
            latest.linear_world = state.velocity();
            latest.motion_time = Clock::now();
            latest.has_motion = true;
        }, 1);

        std::cout << "time_s,state_age_s,command_age_s";
        for (const auto* field : {"q", "target", "kp", "kd"})
            for (const auto* leg : {"FR", "FL", "RR", "RL"})
                for (const auto* joint : {"hip", "thigh", "calf"})
                    std::cout << ',' << field << '_' << leg << '_' << joint;
        std::cout << ",motion_age_s,lin_vel_x,lin_vel_y,lin_vel_z,ang_vel_x,ang_vel_y,ang_vel_z"
                  << ",cmd_lin_vel_x,cmd_lin_vel_y,cmd_ang_vel_z\n" << std::flush << std::setprecision(9);
        const auto start = Clock::now();
        auto deadline = start;
        const auto interval = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / rate));
        while (running) {
            const auto now = Clock::now();
            const double elapsed = std::chrono::duration<double>(now - start).count();
            if (duration > 0 && elapsed >= duration) break;
            Snapshot sample;
            {
                std::lock_guard<std::mutex> lock(mutex);
                sample = latest;
            }
            if (sample.has_state && sample.has_command) {
                const auto sample_now = Clock::now();
                std::cout << std::chrono::duration<double>(sample_now - start).count()
                          << ',' << std::chrono::duration<double>(sample_now - sample.state_time).count()
                          << ',' << std::chrono::duration<double>(sample_now - sample.command_time).count();
                for (const auto& values : {sample.measured, sample.target, sample.kp, sample.kd})
                    for (const float value : values) std::cout << ',' << value;
                const double motion_age = sample.has_motion
                    ? std::chrono::duration<double>(sample_now - sample.motion_time).count()
                    : std::numeric_limits<double>::quiet_NaN();
                const auto& q = sample.orientation;
                const Eigen::Quaternionf orientation(q[0], q[1], q[2], q[3]);
                Eigen::Vector3f linear_body = Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN());
                if (sample.has_motion && orientation.coeffs().allFinite() && orientation.squaredNorm() > 0.0f) {
                    // SportModeState carries world-frame linear velocity at the IMU site in native MuJoCo.
                    linear_body = orientation.normalized().conjugate()
                        * Eigen::Map<const Eigen::Vector3f>(sample.linear_world.data());
                }
                std::cout << ',' << motion_age << ',' << linear_body.x() << ',' << linear_body.y() << ',' << linear_body.z();
                for (const auto& values : {sample.angular_body, sample.joystick_request})
                    for (const float value : values) std::cout << ',' << value;
                std::cout << '\n' << std::flush;
            }
            deadline += interval;
            if (deadline < Clock::now()) deadline = Clock::now();
            std::this_thread::sleep_until(deadline);
        }
        motion.CloseChannel();
        commands.CloseChannel();
        states.CloseChannel();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "go2_joint_logger: " << error.what() << '\n';
        return 1;
    }
}
