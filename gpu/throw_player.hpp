#pragma once
#include "world_import.hpp"

// puts the player on random terrain, or on a body that normally sleeps, with random speeds; no game scripts run
inline void throw_player(const LevelStore &level, b2World &w, bool motors) {
    auto unit = [] { return float32(std::rand()) / float32(RAND_MAX) * 2.0f - 1.0f; };
    static std::vector<b2Fixture *> targets;
    std::vector<b2Body *> body;
    for (b2Body *b = w.m_bodyList; b; b = b->m_next) {
        body.push_back(b);
    }
    if (targets.empty()) {
        for (b2Fixture *f : level.fixture) {
            if (f && !f->m_isSensor && f->m_body->m_type == b2_staticBody) {
                targets.push_back(f);
            }
        }
    }
    const int sleepers[3] = {2, 6, 14};
    b2Body *near = std::rand() % 3 ? nullptr : body[sleepers[std::rand() % 3]];
    b2AABB box = near ? near->m_fixtureList->GetAABB(0) : targets[size_t(std::rand()) % targets.size()]->GetAABB(0);
    b2Vec2 shift = box.GetCenter() + b2Vec2(2.0f * unit(), 3.0f + 2.0f * unit()) - body[9]->GetPosition();
    b2Vec2 v(30.0f * unit(), 30.0f * unit());
    // the player's chain and the arm; the crane, the sleepers and the terrain stay
    for (int k : {0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 12}) {
        body[k]->SetTransform(body[k]->GetPosition() + shift, body[k]->GetAngle());
        body[k]->SetLinearVelocity(v), body[k]->SetAngularVelocity(5.0f * unit());
    }
    for (b2Joint *j = w.m_jointList; j && motors; j = j->m_next) {
        if (j->GetType() == e_prismaticJoint) {
            static_cast<b2PrismaticJoint *>(j)->SetMotorSpeed(20.0f * unit());
        }
        if (j->GetType() == e_revoluteJoint) {
            static_cast<b2RevoluteJoint *>(j)->SetMotorSpeed(20.0f * unit());
        }
    }
}
