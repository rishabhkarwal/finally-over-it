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

// what a Joint2D component keeps about its joint, as tools/dump writes it; Unity rebuilds the b2Joint from these
struct JointSettings {
    float anchor[2];
    float connected_anchor[2];
    float motor_speed; // degrees for a hinge
    float max_motor;   // torque for a hinge, force for a slider
    float lower;
    float upper;
    float angle; // of the slider's axis, in degrees
    float damping;
    float frequency;
    bool swapped;
    bool auto_anchor;
    bool auto_angle;
    bool collide_connected;
    bool use_motor;
    bool use_limits;
    bool pad[2];
};

struct Joint2D {
    b2Joint *joint = nullptr;
    int32_t own = -1;       // hierarchy index of the component's transform (body A)
    int32_t connected = -1; // hierarchy index of the connected body's transform (body B)
    JointSettings set{};
};

// HingeJoint2D::SetMotor: stores the clamped degrees, then one float32 multiply to radians
inline void set_hinge_motor(Joint2D &u, float speed, float max_torque) {
    u.set.motor_speed = clamp_motor(speed);
    u.set.max_motor = clamp_torque(max_torque);
    u.set.use_motor = true;
    auto *j = static_cast<b2RevoluteJoint *>(u.joint);
    j->EnableMotor(true);
    j->SetMotorSpeed(u.set.motor_speed * DEG2RAD);
    j->SetMaxMotorTorque(u.set.max_motor);
}

// SliderJoint2D::SetMotor: the speed goes through unconverted
inline void set_slider_motor(Joint2D &u, float speed, float max_force) {
    u.set.motor_speed = clamp_motor(speed);
    u.set.max_motor = clamp_torque(max_force);
    u.set.use_motor = true;
    auto *j = static_cast<b2PrismaticJoint *>(u.joint);
    j->EnableMotor(true);
    j->SetMotorSpeed(u.set.motor_speed);
    j->SetMaxMotorForce(u.set.max_motor);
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

// Joint2D::Create: puts a new joint of `type` in the place of `u.joint`, if there is one
inline void create_joint(b2World *w, Joint2D &u, const Hierarchy &h, b2JointType type, b2Body *a, b2Body *b,
                         float reference_angle) {
    if (u.own < 0 || u.connected < 0) {
        throw std::runtime_error("create_joint: a joint without a connected Rigidbody2D is not ported");
    }
    const F4 sa = world_scale_lossy(h, u.own);
    const F4 sb = world_scale_lossy(h, u.connected);
    const b2Vec2 la{u.set.anchor[0] * sa.x, u.set.anchor[1] * sa.y};
    const b2Vec2 lb{u.set.connected_anchor[0] * sb.x, u.set.connected_anchor[1] * sb.y};
    b2RevoluteJointDef hinge;
    b2WeldJointDef weld;
    b2PrismaticJointDef slider;
    b2JointDef *d = nullptr;
    if (type == e_revoluteJoint) {
        hinge.localAnchorA = la;
        hinge.localAnchorB = lb;
        hinge.referenceAngle = reference_angle;
        hinge.enableLimit = u.set.use_limits;
        hinge.lowerAngle = u.set.lower * DEG2RAD;
        hinge.upperAngle = u.set.upper * DEG2RAD;
        ordered(hinge.lowerAngle, hinge.upperAngle);
        hinge.enableMotor = u.set.use_motor;
        hinge.motorSpeed = u.set.motor_speed * DEG2RAD;
        hinge.maxMotorTorque = u.set.max_motor;
        d = &hinge;
    } else if (type == e_weldJoint) {
        weld.localAnchorA = la;
        weld.localAnchorB = lb;
        weld.referenceAngle = reference_angle;
        weld.frequencyHz = u.set.frequency;
        weld.dampingRatio = u.set.damping;
        d = &weld;
    } else if (type == e_prismaticJoint) {
        if (u.set.auto_angle) {
            throw std::runtime_error("create_joint: SliderJoint2D autoConfigureAngle is not ported");
        }
        slider.localAnchorA = la;
        slider.localAnchorB = lb;
        const SinCos axis = sincosf(u.set.angle * DEG2RAD);
        slider.localAxisA = {axis.cos, axis.sin};
        slider.referenceAngle = reference_angle;
        slider.enableLimit = u.set.use_limits;
        slider.lowerTranslation = u.set.lower;
        slider.upperTranslation = u.set.upper;
        ordered(slider.lowerTranslation, slider.upperTranslation);
        slider.enableMotor = u.set.use_motor;
        slider.maxMotorForce = u.set.max_motor;
        slider.motorSpeed = u.set.motor_speed;
        d = &slider;
    } else {
        throw std::runtime_error("create_joint: joint type " + std::to_string(type) + " is not ported");
    }
    d->bodyA = a;
    d->bodyB = b;
    d->collideConnected = u.set.collide_connected;
    if (u.joint != nullptr) {
        d->userData = u.joint->GetUserData();
        w->DestroyJoint(u.joint);
    }
    // Joint2D::FinalizeCreateJoint
    u.joint = w->CreateJoint(d);
    // shortcut: Unity skips the wake on one body flag, unset in recorded worlds; port it once its meaning is known
    a->SetAwake(true);
    b->SetAwake(true);
}

// Joint2D::ReCreate while playing: Cleanup keeps the reference angle, then Create builds a fresh joint
inline void recreate_joint(b2World *w, Joint2D &u, const Hierarchy &h) {
    if (u.set.auto_anchor) {
        throw std::runtime_error("recreate_joint: autoConfigureConnectedAnchor is not ported");
    }
    b2Joint *j = u.joint;
    const b2JointType type = j->GetType();
    const float angle = type == e_revoluteJoint    ? static_cast<b2RevoluteJoint *>(j)->GetReferenceAngle()
                        : type == e_weldJoint      ? static_cast<b2WeldJoint *>(j)->GetReferenceAngle()
                        : type == e_prismaticJoint ? static_cast<b2PrismaticJoint *>(j)->GetReferenceAngle()
                                                   : 0.0F;
    create_joint(w, u, h, type, j->GetBodyA(), j->GetBodyB(), angle);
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
