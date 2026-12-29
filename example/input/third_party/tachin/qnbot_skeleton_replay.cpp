// Offline adapter for the vendor C API installed by Tachin.
// stdin: relative time, valid mask, then five (xyz, row-major rotation) poses.
// stdout: header with node names, then one wrist-local xyz row per input.
#include <qnbot_hand/qnbot_hand.hpp>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: qnbot_skeleton_replay CALIBRATION_YAML left|right\n";
        return 2;
    }
    try {
        const std::string side = argv[2];
        if (side != "left" && side != "right") throw std::runtime_error("invalid hand side");
        const auto hand = side == "left" ? QH_HAND_SIDE_LEFT : QH_HAND_SIDE_RIGHT;
        const qh_engine_options_t options{
            sizeof(qh_engine_options_t), QH_ABI_VERSION_MAJOR,
            qnbot::hand::string_view(argv[1]), {}, {},
        };
        qh_engine_t* handle = nullptr;
        if (const auto status = qh_engine_create(&options, &handle); status != QH_STATUS_OK)
            throw qnbot::hand::Error(status, qh_last_error());
        qnbot::hand::Engine engine(handle);
        std::vector<double> joints(engine.joint_count());
        std::vector<qh_skeleton_pose_t> poses(engine.skeleton_node_count());
        if (poses.size() != 25) throw std::runtime_error("expected 25 SDK skeleton nodes");
        std::cout << "NODES";
        for (size_t i = 0; i < poses.size(); ++i) std::cout << ' ' << engine.skeleton_node_name(i);
        std::cout << std::endl << std::setprecision(12);
        qh_joint_command_buffer_t output{
            sizeof(output), QH_ABI_VERSION_MAJOR, 0, hand, 0, joints.size(), joints.data(),
        };
        qh_skeleton_pose_buffer_t skeleton{
            sizeof(skeleton), QH_ABI_VERSION_MAJOR, 0, hand, 0, poses.size(), poses.data(),
        };
        qh_glove_frame_t frame{};
        frame.struct_size = sizeof(frame);
        frame.abi_version_major = QH_ABI_VERSION_MAJOR;
        const std::string id = "glove.~." + side;
        frame.glove_id = qnbot::hand::string_view(id);
        frame.hand_side = hand;
        for (int i : {0, 4, 8}) frame.root_pose.rotation_row_major[i] = 1;
        while (std::cin >> frame.timestamp_sec >> frame.fingertip_local_mask) {
            for (auto& tip : frame.fingertip_local) {
                for (double& x : tip.position_m) std::cin >> x;
                for (double& x : tip.rotation_row_major) std::cin >> x;
            }
            if (!std::cin) throw std::runtime_error("incomplete EMF frame");
            frame.fingertip_world_mask = frame.fingertip_local_mask;
            std::copy_n(frame.fingertip_local, QH_FINGER_COUNT, frame.fingertip_world);
            engine.step(frame, output);
            engine.last_skeleton_pose(skeleton);
            if (skeleton.node_count != poses.size()) throw std::runtime_error("incomplete SDK skeleton");
            std::cout << "POSE";
            for (const auto& pose : poses)
                for (double x : pose.position_m) std::cout << ' ' << x;
            std::cout << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "QnBot skeleton replay: " << e.what() << '\n';
        return 1;
    }
}
