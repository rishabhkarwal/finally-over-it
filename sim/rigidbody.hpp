#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <Box2D/Box2D.h>

#include "../recs/native.hpp"
#include "transform.hpp"

namespace goi {

// Unity's RigidbodyMovementState2D linear half: MovePosition overrides the velocity for one step, then restores it
struct MoveState {
    bool pending = false;
    b2Vec2 saved{0.0F, 0.0F};
    float drag = 0.0F;
};

// Rigidbody2D::MovePosition on a non-static body
inline void move_position(b2Body *b, MoveState &m, b2Vec2 target, float fixed_delta_time) {
    if (!m.pending) {
        m.saved = b->GetLinearVelocity();
    }
    const float inv = 1.0F / fixed_delta_time;
    const b2Vec2 p = b->GetPosition();
    const b2Vec2 v{inv * (target.x - p.x), inv * (target.y - p.y)};
    b->SetLinearVelocity(v); // wakes when v.v > 0, as MovePosition does
    b->SetLinearDamping(0.0F);
    m.pending = true;
}

// Rigidbody2D::SetVelocity: while a move is pending the value waits for the step's end
inline void set_velocity(b2Body *b, MoveState &m, b2Vec2 v) {
    if (m.pending) {
        m.saved = v;
        return;
    }
    b->SetLinearVelocity(v);
}

// RigidbodyMovementState2D::ResetLinearMoveState, after the step
inline void reset_move(b2Body *b, MoveState &m) {
    if (!m.pending) {
        return;
    }
    m.pending = false;
    b->SetLinearVelocity(m.saved);
    b->SetLinearDamping(m.drag);
}

inline float clamp_motor(float s) {
    return s < -1e6F ? -1e6F : (1e6F < s ? 1e6F : s);
}

inline float clamp_torque(float t) {
    return t < 0.0F ? 0.0F : (1e6F < t ? 1e6F : t);
}

constexpr float DEG2RAD = 0.017453292F;

// a Joint2D component: Unity keeps each joint's settings here and rebuilds the b2Joint from them
struct Joint2D {
    b2Joint *joint = nullptr;
    int32_t own = -1;       // hierarchy index of the component's transform (body A)
    int32_t connected = -1; // hierarchy index of the connected body's transform (body B)
    std::array<std::uint8_t, native::joint2d::end> comp{};

    [[nodiscard]] float at(std::size_t o) const {
        float v = 0.0F;
        std::memcpy(&v, comp.data() + o, 4);
        return v;
    }
    void put(std::size_t o, float v) { std::memcpy(comp.data() + o, &v, 4); }
};

// HingeJoint2D::SetMotor: stores the clamped degrees, then one float32 multiply to radians
inline void set_hinge_motor(Joint2D &u, float speed, float max_torque) {
    u.put(native::hinge2d::motor_speed, clamp_motor(speed));
    u.put(native::hinge2d::max_motor, clamp_torque(max_torque));
    u.comp[native::hinge2d::use_motor] = 1;
    auto *j = static_cast<b2RevoluteJoint *>(u.joint);
    j->EnableMotor(true);
    j->SetMotorSpeed(u.at(native::hinge2d::motor_speed) * DEG2RAD);
    j->SetMaxMotorTorque(u.at(native::hinge2d::max_motor));
}

// SliderJoint2D::SetMotor: the speed goes through unconverted
inline void set_slider_motor(Joint2D &u, float speed, float max_force) {
    u.put(native::slider2d::motor_speed, clamp_motor(speed));
    u.put(native::slider2d::max_motor, clamp_torque(max_force));
    u.comp[native::slider2d::use_motor] = 1;
    auto *j = static_cast<b2PrismaticJoint *>(u.joint);
    j->EnableMotor(true);
    j->SetMotorSpeed(u.at(native::slider2d::motor_speed));
    j->SetMaxMotorForce(u.at(native::slider2d::max_motor));
}

constexpr float RAD2DEG = 57.29578F;

// HingeJoint2D::GetReferenceAngle: the b2 reference angle times Rad2Deg in float32
inline float hinge_reference_angle(const Joint2D &u) {
    return static_cast<const b2RevoluteJoint *>(u.joint)->GetReferenceAngle() * RAD2DEG;
}

// HingeJoint2D::GetJointAngle
inline float hinge_joint_angle(const Joint2D &u) {
    return static_cast<const b2RevoluteJoint *>(u.joint)->GetJointAngle() * RAD2DEG;
}

// Joint2D::GetReactionTorqueFixedTime: 0 below a 1e-4 step, else the torque at 1 / fixedDeltaTime
inline float reaction_torque_fixed(const Joint2D &u, float fixed_delta_time) {
    return 0.0001F > fixed_delta_time ? 0.0F : u.joint->GetReactionTorque(1.0F / fixed_delta_time);
}

inline void ordered(float &lower, float &upper) {
    if (lower > upper) {
        std::swap(lower, upper);
    }
}

// Joint2D::ReCreate while playing: Cleanup keeps the reference angle, then Create builds a fresh joint
inline void recreate_joint(b2World *w, Joint2D &u, const Hierarchy &h) {
    b2Joint *j = u.joint;
    b2Body *a = j->GetBodyA();
    b2Body *b = j->GetBodyB();
    const b2JointType type = j->GetType();
    if (u.own < 0 || u.connected < 0) {
        throw std::runtime_error("recreate_joint: a joint without a connected Rigidbody2D is not ported");
    }
    if (u.comp[native::joint2d::auto_anchor] != 0) {
        throw std::runtime_error("recreate_joint: autoConfigureConnectedAnchor is not ported");
    }
    const F4 sa = world_scale_lossy(h, u.own);
    const F4 sb = world_scale_lossy(h, u.connected);
    const b2Vec2 la{u.at(native::joint2d::anchor) * sa.x, u.at(native::joint2d::anchor_y) * sa.y};
    const b2Vec2 lb{u.at(native::joint2d::connected_anchor) * sb.x, u.at(native::joint2d::connected_anchor_y) * sb.y};
    b2RevoluteJointDef hinge;
    b2WeldJointDef weld;
    b2PrismaticJointDef slider;
    b2JointDef *d = nullptr;
    if (type == e_revoluteJoint) {
        u.put(native::hinge2d::reference, static_cast<b2RevoluteJoint *>(j)->GetReferenceAngle());
        u.comp[native::hinge2d::has_reference] = 1;
        hinge.localAnchorA = la;
        hinge.localAnchorB = lb;
        hinge.referenceAngle = u.at(native::hinge2d::reference);
        hinge.enableLimit = u.comp[native::hinge2d::use_limits] != 0;
        hinge.lowerAngle = u.at(native::hinge2d::lower) * DEG2RAD;
        hinge.upperAngle = u.at(native::hinge2d::upper) * DEG2RAD;
        ordered(hinge.lowerAngle, hinge.upperAngle);
        hinge.enableMotor = u.comp[native::hinge2d::use_motor] != 0;
        hinge.motorSpeed = u.at(native::hinge2d::motor_speed) * DEG2RAD;
        hinge.maxMotorTorque = u.at(native::hinge2d::max_motor);
        d = &hinge;
    } else if (type == e_weldJoint) {
        u.put(native::weld2d::reference, static_cast<b2WeldJoint *>(j)->GetReferenceAngle());
        u.comp[native::weld2d::has_reference] = 1;
        weld.localAnchorA = la;
        weld.localAnchorB = lb;
        weld.referenceAngle = u.at(native::weld2d::reference);
        weld.frequencyHz = u.at(native::weld2d::frequency);
        weld.dampingRatio = u.at(native::weld2d::damping);
        d = &weld;
    } else if (type == e_prismaticJoint) {
        if (u.comp[native::slider2d::auto_angle] != 0) {
            throw std::runtime_error("recreate_joint: SliderJoint2D autoConfigureAngle is not ported");
        }
        u.put(native::slider2d::reference, static_cast<b2PrismaticJoint *>(j)->GetReferenceAngle());
        u.comp[native::slider2d::has_reference] = 1;
        slider.localAnchorA = la;
        slider.localAnchorB = lb;
        const SinCos axis = sincosf(u.at(native::slider2d::angle) * DEG2RAD);
        slider.localAxisA = {axis.cos, axis.sin};
        slider.referenceAngle = u.at(native::slider2d::reference);
        slider.enableLimit = u.comp[native::slider2d::use_limits] != 0;
        slider.lowerTranslation = u.at(native::slider2d::lower);
        slider.upperTranslation = u.at(native::slider2d::upper);
        ordered(slider.lowerTranslation, slider.upperTranslation);
        slider.enableMotor = u.comp[native::slider2d::use_motor] != 0;
        slider.maxMotorForce = u.at(native::slider2d::max_motor);
        slider.motorSpeed = u.at(native::slider2d::motor_speed);
        d = &slider;
    } else {
        throw std::runtime_error("recreate_joint: joint type " + std::to_string(type) + " is not ported");
    }
    d->userData = j->GetUserData();
    d->bodyA = a;
    d->bodyB = b;
    d->collideConnected = u.comp[native::joint2d::collide_connected] != 0;
    w->DestroyJoint(j);
    // Joint2D::FinalizeCreateJoint
    u.joint = w->CreateJoint(d);
    // shortcut: Unity skips the wake on one body flag, unset in recorded worlds; port it once its meaning is known
    a->SetAwake(true);
    b->SetAwake(true);
    u.comp[native::joint2d::created] = 1;
}

// the rest of Collider2D::RecalculateContacts once its fixtures are refiltered: a static body sleeps,
// any other wakes, and each of its contacts remixes friction and restitution
inline void remix_contacts(b2Body *b) {
    b->SetAwake(b->GetType() != b2_staticBody);
    for (b2ContactEdge *e = b->GetContactList(); e != nullptr; e = e->next) {
        b2Contact *c = e->contact;
        const float ra = c->GetFixtureA()->GetRestitution();
        const float rb = c->GetFixtureB()->GetRestitution();
        c->SetFriction(std::sqrt(c->GetFixtureA()->GetFriction() * c->GetFixtureB()->GetFriction()));
        c->SetRestitution(rb < ra ? ra : rb);
    }
}

// SyncTransforms on a moved body: SetTransform at its angle, then RecalculateContacts
inline void sync_position(b2Body *b, b2Vec2 p) {
    b->SetTransform(p, b->GetAngle());
    for (b2Fixture *f = b->GetFixtureList(); f != nullptr; f = f->GetNext()) {
        f->Refilter();
    }
    remix_contacts(b);
}

// Collider2D::SetMaterial, which runs even when the material is unchanged, so it wakes the body
inline void set_material(const std::vector<b2Fixture *> &fixtures, float friction, float bounciness) {
    for (b2Fixture *f : fixtures) {
        f->SetFriction(friction);
        f->SetRestitution(bounciness);
    }
    for (b2Fixture *f : fixtures) {
        f->Refilter();
    }
    if (!fixtures.empty()) {
        remix_contacts(fixtures.front()->GetBody());
    }
}

} // namespace goi
