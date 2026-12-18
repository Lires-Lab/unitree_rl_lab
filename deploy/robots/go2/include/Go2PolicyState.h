#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

#include "FSM/FSMState.h"
#include "Go2Diagnostics.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

class State_RLBase : public FSMState
{
public:
    State_RLBase(int state_mode, std::string state_string);
    ~State_RLBase() { exit(); }

    void enter() override;
    void run() override;
    void pre_run() override;
    void post_run() override;
    void exit() override;

private:
    using Clock = std::chrono::steady_clock;
    void update_policy();
    void set_passive_gains();
    float smoothing_alpha = 1.f;
    std::unique_ptr<go2::Trace> trace;
    go2::PolicySample latest;  // protected by policy_mutex
    go2::Row row;  // FSM thread only
    Clock::time_point origin = Clock::now(), frame{};

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    std::atomic<bool> running{false};
    std::atomic<bool> faulted{false};
    std::mutex policy_mutex;
    std::vector<float> targets;
    std::vector<float> standing_targets;
    std::vector<float> passive_damping;
    std::array<float, 3> operator_input{};
    Clock::time_point entered_at{};
    Clock::time_point newest_target{};
    Clock::time_point blend_start{};
};

REGISTER_FSM(State_RLBase)
