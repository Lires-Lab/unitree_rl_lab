#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "Go2PolicyState.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "unitree_articulation.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

class StandingGo2 : public isaaclab::Articulation
{
public:
    void update() override
    {
        data.root_ang_vel_b.setZero();
        data.projected_gravity_b = data.GRAVITY_VEC_W;
        data.root_quat_w = Eigen::Quaternionf::Identity();
        data.joint_pos = data.default_joint_pos;
        data.joint_vel.setZero();
        data.joystick = &joystick_;
    }
private:
    unitree::common::UnitreeJoystick joystick_;
};

void connect_feedback()
{
    FSMState::lowstate = std::make_shared<LowState_t>();
    FSMState::lowstate->set_timeout_ms(50);
    auto deadline = Clock::now() + 3s;
    while (FSMState::lowstate->isTimeout()) {
        if (Clock::now() >= deadline) throw std::runtime_error("No fresh Go2 LowState");
        std::this_thread::sleep_for(20ms);
    }
}

void ensure_no_command_stream()
{
    using LowCmd = unitree_go::msg::dds_::LowCmd_;
    std::atomic<bool> received{false};
    unitree::robot::ChannelSubscriber<LowCmd> monitor("rt/lowcmd");
    monitor.InitChannel([&](const void *) { received = true; }, 1);
    const auto deadline = Clock::now() + 1s;
    while (!received && Clock::now() < deadline) std::this_thread::sleep_for(10ms);
    if (received) throw std::runtime_error("Existing LowCmd traffic. Motor output stays disabled");
}

void ensure_stock_released()
{
    unitree::robot::b2::MotionSwitcherClient client;
    client.SetTimeout(3.0f);
    client.Init();
    std::string form, name;
    const auto status = client.CheckMode(form, name);
    if (status != 0 || !name.empty()) {
        throw std::runtime_error("Go2 did not confirm released stock control. Motor output stays disabled");
    }
}

void check_policy(const std::shared_ptr<isaaclab::Articulation>& robot)
{
    go2::read_alpha(param::config["FSM"]["Velocity"]);
    const auto policy_dir = param::parser_policy_dir(
        param::config["FSM"]["Velocity"]["policy_dir"].as<std::string>());
    const auto deploy = YAML::LoadFile(policy_dir / "params" / "deploy.yaml");
    if (deploy["observations"]["base_lin_vel"]) {
        throw std::runtime_error("Hardware preflight requires an actor without base linear velocity");
    }
    isaaclab::ManagerBasedRLEnv env(deploy, robot);
    env.alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");
    env.reset();
    const auto step = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(env.step_dt));
    if (step <= Clock::duration::zero()) throw std::runtime_error("Invalid policy period");
    const auto count = FSMState::lowstate ? 50 : 10;
    double slowest_ms = 0;
    for (int i = 0; i < count; ++i) {
        const auto started = Clock::now();
        if (FSMState::lowstate) {
            if (FSMState::lowstate->isTimeout()) throw std::runtime_error("LowState went stale during preflight");
            FSMState::lowstate->update();
        }
        env.step();
        const auto targets = env.action_manager->processed_actions();
        if (targets.size() != 12 ||
            !std::all_of(targets.begin(), targets.end(), [](float q) { return std::isfinite(q); }) ||
            !std::isfinite(robot->data.root_quat_w.norm()) ||
            std::abs(robot->data.root_quat_w.norm() - 1.0f) > 0.1f) {
            throw std::runtime_error("Invalid joint targets or IMU orientation during preflight");
        }
        const auto elapsed = Clock::now() - started;
        if (elapsed >= step) throw std::runtime_error("Policy preflight exceeded the inference period");
        slowest_ms = std::max(slowest_ms, std::chrono::duration<double, std::milli>(elapsed).count());
        if (FSMState::lowstate) std::this_thread::sleep_until(started + step);
    }
    spdlog::info("Policy preflight passed. {} steps, 12 finite targets, max {:.2f} ms",
                 count, slowest_ms);
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        param::po::options_description go2_options;
        go2_options.add_options()
            ("check-policy", "run policy checks without creating a motor command publisher")
            ("arm", "enable motor output after explicit stock release");
        auto vm = param::helper(argc, argv, go2_options);
        const auto network = vm["network"].as<std::string>();
        const bool preflight = vm.count("check-policy");
        const bool simulation = network == "lo";
        const bool armed = vm.count("arm");
        if ((preflight && armed) || (!preflight && !simulation && (!armed || network.empty()))) {
            throw std::runtime_error("Use --check-policy for a dry run, or explicitly select --network and --arm");
        }

        if (!simulation || preflight) check_policy(std::make_shared<StandingGo2>());
        if (preflight && network.empty()) return 0;

        unitree::robot::ChannelFactory::Instance()->Init(0, network);
        connect_feedback();
        if (preflight || !simulation) {
            check_policy(std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate));
        }
        if (preflight) return 0;
        if (!simulation) {
            ensure_stock_released();
            if (FSMState::lowstate->isJoystickTimeout()) throw std::runtime_error("Handheld input unavailable");
        }
        ensure_no_command_stream();

        FSMState::lowcmd = std::make_unique<LowCmd_t>();
        auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
        fsm->start();

        std::cout << "Press [L2 + A] for FixStand. Once settled, press [Start] for the policy.\n";
        std::cout << "Press [L2 + B] for Passive.\n";
        while (true) sleep(1);
    } catch (const std::exception& error) {
        spdlog::error("{}", error.what());
        return 1;
    }
}

