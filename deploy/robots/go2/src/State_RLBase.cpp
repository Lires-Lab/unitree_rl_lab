#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <cmath>

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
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

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );
}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
    }
}
