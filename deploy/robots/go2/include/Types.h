#pragma once

#include "unitree/dds_wrapper/robots/go2/go2.h"

// Only the FSM edits this staging frame, including during state transitions.
// The SDK computes CRC and copies the shared frame on a separate thread.
class LowCmd_t {
    unitree::robot::go2::publisher::LowCmd publisher;
public:
    unitree_go::msg::dds_::LowCmd_ msg_ = publisher.msg_;
    unsigned busy = 0;
    void unlockAndPublish() {
        if (!publisher.trylock()) {
            ++busy; // keep the FSM responsive and retry with the next fresh frame
            return;
        }
        publisher.msg_ = msg_;
        publisher.unlockAndPublish();
    }
};
using LowState_t = unitree::robot::go2::subscription::LowState;