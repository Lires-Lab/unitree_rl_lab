#include "Go2PolicyState.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"
#include <cmath>

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    smoothing_alpha = go2::read_alpha(cfg);
    if (cfg["timing_enabled"].as<bool>(false)) trace = std::make_unique<go2::Trace>(smoothing_alpha);
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    auto deploy = YAML::LoadFile(policy_dir / "params" / "deploy.yaml");
    if (deploy["observations"]["base_lin_vel"]) {
        // Go2Rl's flat actor also observes COM linear velocity. Native MuJoCo
        // publishes world-frame velocity at the IMU site in SportModeState.
        const auto velocity_cfg = deploy["mujoco_velocity"];
        if (!velocity_cfg || velocity_cfg["source"].as<std::string>() != "sportmodestate_world_imu")
            throw std::runtime_error("base_lin_vel requires the Go2Rl MuJoCo deployment adapter.");
        if (param::network_interface != "lo")
            throw std::runtime_error("This imported policy uses simulator velocity. Pass --network lo for MuJoCo.");
        const auto offset = velocity_cfg["sensor_to_com_b"].as<std::vector<float>>();
        if (offset.size() != 3 || !std::all_of(offset.begin(), offset.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Invalid IMU-to-COM offset in deploy.yaml.");
        const Eigen::Vector3f sensor_to_com(offset[0], offset[1], offset[2]);
        auto motion = std::make_shared<unitree::robot::go2::subscription::SportModeState>();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (motion->isTimeout() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (motion->isTimeout()) throw std::runtime_error("No MuJoCo SportModeState linear velocity received.");
        isaaclab::observations_map()["base_lin_vel"] =
            [motion, sensor_to_com](isaaclab::ManagerBasedRLEnv* env, YAML::Node) {
                std::lock_guard<std::mutex> lock(motion->mutex_);
                const auto& v = motion->msg_.velocity();
                const auto& data = env->robot->data;
                const Eigen::Vector3f velocity = data.root_quat_w.conjugate() * Eigen::Vector3f(v[0], v[1], v[2])
                    + data.root_ang_vel_b.cross(sensor_to_com);
                return std::vector<float>{velocity.x(), velocity.y(), velocity.z()};
            };
        registered_checks.emplace_back(
            [motion] { return motion->isTimeout(); }, FSMStringMap.right.at("Passive"));
        spdlog::info("Go2Rl adapter: 48 observations, simulator COM velocity from SportModeState.");
    }

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        deploy,
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    passive_damping = param::config["FSM"]["Passive"]["kd"].as<std::vector<float>>();
    this->registered_checks.emplace_back(
        std::make_pair(
            [this] { return faulted.load(); },
            FSMStringMap.right.at("Passive")
        )
    );
}

void State_RLBase::enter()
{
    ++row.session;
    latest = {};
    frame = {};
    standing_targets.clear();
    for (const auto motor : env->robot->data.joint_ids_map) {
        standing_targets.push_back(lowcmd->msg_.motor_cmd()[motor].q());
    }
    entered_at = Clock::now();
    newest_target = blend_start = Clock::time_point{};
    operator_input = {lowstate->joystick.lx(), lowstate->joystick.ly(), lowstate->joystick.rx()};
    faulted = false;
    running = true;
    policy_thread = std::thread([this] { update_policy(); });
}

void State_RLBase::update_policy()
{
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(env->step_dt));
    auto next = Clock::now();
    unitree::common::UnitreeJoystick input;
    input.lx.smooth = input.ly.smooth = input.rx.smooth = 1.0f;
    input.lx.deadzone = input.ly.deadzone = input.rx.deadzone = 0.0f;
    env->robot->data.joystick = &input;
    try {
        const auto update_input = [&] {
            std::lock_guard<std::mutex> lock(policy_mutex);
            input.lx(operator_input[0]);
            input.ly(operator_input[1]);
            input.rx(operator_input[2]);
        };
        update_input();
        env->reset();
        auto previous = standing_targets;
        auto last = Clock::time_point{};
        go2::PolicySample sample;
        while (running && !faulted) {
            const auto sampled_at = Clock::now();
            update_input();
            Clock::time_point stamps[2];
            const auto begin = Clock::now();
            env->step(trace ? stamps : nullptr);
            auto next_targets = env->action_manager->processed_actions();
            if (next_targets.size() != standing_targets.size() ||
                !std::all_of(next_targets.begin(), next_targets.end(), [](float q) { return std::isfinite(q); }) ||
                isaaclab::mdp::bad_orientation(env.get(), 1.0)) {
                throw std::runtime_error("Invalid policy targets or body orientation");
            }
            go2::smooth(next_targets, previous, smoothing_alpha);
            if (smoothing_alpha != 1.f) previous = next_targets;
            const auto before_lock = Clock::now();
            {
                std::lock_guard<std::mutex> lock(policy_mutex);
                if (trace) {
                    const auto ready = Clock::now();
                    ++sample.id;
                    sample.period = last == Clock::time_point{} ? 0 : go2::ms(sampled_at-last);
                    last = sampled_at;
                    sample.late = go2::ms(sampled_at-next);
                    sample.obs = go2::ms(stamps[0]-begin);
                    sample.inference = go2::ms(stamps[1]-stamps[0]);
                    sample.process = go2::ms(before_lock-stamps[1]);
                    sample.wait = go2::ms(begin-sampled_at + ready-before_lock);
                    sample.total = go2::ms(ready-sampled_at);
                    latest = sample;
                }
                newest_target = sampled_at;
                targets = std::move(next_targets);
            }
            next += period;
            const auto now = Clock::now();
            if (next <= now) {
                const auto missed = (now - next) / period + 1;
                sample.skipped += missed;
                next += missed * period;
            }
            std::this_thread::sleep_until(next);
        }
    } catch (const std::exception& error) {
        faulted = true;
        spdlog::error("Go2 policy stopped: {}", error.what());
    }
    env->robot->data.joystick = &lowstate->joystick;
}

void State_RLBase::set_passive_gains()
{
    for (size_t i = 0; i < passive_damping.size(); ++i) {
        auto &motor = lowcmd->msg_.motor_cmd()[i];
        motor.kp() = motor.dq() = motor.tau() = 0;
        motor.kd() = passive_damping[i];
    }
}

void State_RLBase::pre_run()
{
    if (trace) {
        const auto start = Clock::now();
        row.period = frame == Clock::time_point{} ? 0 : go2::ms(start-frame);
        frame = start;
        row.time = go2::ms(start-origin)/1000;
    }
    FSMState::pre_run();
}

void State_RLBase::post_run()
{
    const auto start = Clock::now();
    FSMState::post_run();
    if (!trace) return;
    row.handoff = go2::ms(Clock::now()-start);
    row.busy = lowcmd->busy;
    row.fault = faulted.load();
    row.tick = row.zeros = -1;
    // Snapshot after handoff. A repeated tick is the same feedback sample.
    {
        std::unique_lock<std::mutex> lock(lowstate->mutex_, std::try_to_lock);
        if (lock) {
            row.tick = lowstate->msg_.tick();
            row.zeros = 0;
            for (int i = 0; i < 12; ++i)
                row.zeros += lowstate->msg_.motor_state()[i].tau_est() == 0.f;
        }
    }
    trace->push(row);
}

void State_RLBase::run()
{
    const auto now = Clock::now();
    const auto max_age = std::chrono::duration<double>(3 * env->step_dt);
    std::lock_guard<std::mutex> lock(policy_mutex);
    const auto has_target = newest_target != Clock::time_point{};
    if (trace) {
        const auto locked = Clock::now();
        row.wait = go2::ms(locked-now);
        row.policy = latest;
        row.age = has_target ? go2::ms(locked-newest_target) : -1;
    }
    if (faulted || lowstate->isTimeout() || lowstate->isJoystickTimeout() ||
        now - (has_target ? newest_target : entered_at) >= max_age) {
        faulted = true;
        set_passive_gains();
        return;
    }
    operator_input = {lowstate->joystick.lx(), lowstate->joystick.ly(), lowstate->joystick.rx()};
    if (!has_target) return;  // Keep the standing frame until the first valid inference.
    if (blend_start == Clock::time_point{}) blend_start = now;
    const float alpha = std::min(1.0f, std::chrono::duration<float>(now - blend_start).count() / 0.4f);
    const auto &data = env->robot->data;
    for (size_t i = 0; i < data.joint_ids_map.size(); ++i) {
        const auto id = data.joint_ids_map[i];
        auto &motor = lowcmd->msg_.motor_cmd()[id];
        motor.q() = standing_targets[i] + alpha * (targets[i] - standing_targets[i]);
        motor.kp() = data.joint_stiffness[id];
        motor.kd() = data.joint_damping[id];
        motor.dq() = motor.tau() = 0;
    }
}

void State_RLBase::exit()
{
    running = false;
    if (policy_thread.joinable()) policy_thread.join();
}
