// one island's velocity phase in the fewest bytes: inputs and impulses only, the masses rebuilt each iteration
// the rebuild repeats the stock InitVelocityConstraints expressions, so it gives the same bits as the stored masses
// altered from Box2D 2.3.0, copyright (c) 2006-2011 Erin Catto; zlib licence in third_party/box2d/License.txt
#pragma once
#include "flat_record.hpp"

// bits: type, indexA << 8, indexB << 16, enableMotor << 24, enableLimit << 25, limitState << 26
// p1 p2 p3: motorSpeed maxMotorImpulse motorImpulse (revolute, prismatic) or frequencyHz bias gamma (weld)
// r1 r2: rA rB (revolute, weld) or axis perp (prismatic)
struct CJoint {
    uint32 bits;
    float32 p1, p2, p3;
    b2Vec3 impulse;
    b2Vec2 r1, r2;
    float32 a1, a2, s1, s2;
};
struct CPoint {
    b2Vec2 rA, rB;
    float32 velocityBias, normalImpulse, tangentImpulse;
};
// bits: indexA, indexB << 8, pointCount << 16
struct CContact {
    uint32 bits;
    b2Vec2 normal;
    float32 friction, tangentSpeed;
    CPoint p[2];
};
struct CompactWorld {
    int nj, nc, nb, iters;
    CJoint j[NJ];
    CContact c[NC];
    float32 m[NB], i[NB];
    b2Velocity v[NB];
};

inline float32 inverse_or_zero(float32 det) {
    return det != 0.0f ? 1.0f / det : det;
}

template <class W> inline void rebuild_joint(const W &w, const CJoint &c, b2FlatJoint &j) {
    j.type = b2JointType(c.bits & 255);
    j.indexA = int32((c.bits >> 8) & 255);
    j.indexB = int32((c.bits >> 16) & 255);
    j.mA = w.m[j.indexA], j.mB = w.m[j.indexB], j.iA = w.i[j.indexA], j.iB = w.i[j.indexB];
    float32 mA = j.mA, mB = j.mB, iA = j.iA, iB = j.iB;
    j.impulse = c.impulse;
    if (j.type == e_prismaticJoint) {
        j.axis = c.r1, j.perp = c.r2, j.a1 = c.a1, j.a2 = c.a2, j.s1 = c.s1, j.s2 = c.s2;
        j.motorMass = mA + mB + iA * j.a1 * j.a1 + iB * j.a2 * j.a2;
        if (j.motorMass > 0.0f) {
            j.motorMass = 1.0f / j.motorMass;
        }
        float32 k11 = mA + mB + iA * j.s1 * j.s1 + iB * j.s2 * j.s2;
        float32 k12 = iA * j.s1 + iB * j.s2;
        float32 k13 = iA * j.s1 * j.a1 + iB * j.s2 * j.a2;
        float32 k22 = iA + iB;
        if (k22 == 0.0f) {
            k22 = 1.0f;
        }
        float32 k23 = iA * j.a1 + iB * j.a2;
        float32 k33 = mA + mB + iA * j.a1 * j.a1 + iB * j.a2 * j.a2;
        j.mass.ex.Set(k11, k12, k13);
        j.mass.ey.Set(k12, k22, k23);
        j.mass.ez.Set(k13, k23, k33);
    } else {
        j.rA = c.r1, j.rB = c.r2;
        b2Mat33 K;
        K.ex.x = mA + mB + j.rA.y * j.rA.y * iA + j.rB.y * j.rB.y * iB;
        K.ey.x = -j.rA.y * j.rA.x * iA - j.rB.y * j.rB.x * iB;
        K.ez.x = -j.rA.y * iA - j.rB.y * iB;
        K.ex.y = K.ey.x;
        K.ey.y = mA + mB + j.rA.x * j.rA.x * iA + j.rB.x * j.rB.x * iB;
        K.ez.y = j.rA.x * iA + j.rB.x * iB;
        K.ex.z = K.ez.x;
        K.ey.z = K.ez.y;
        K.ez.z = iA + iB;
        if (j.type == e_revoluteJoint) {
            j.mass = K;
            j.motorMass = iA + iB;
            if (j.motorMass > 0.0f) {
                j.motorMass = 1.0f / j.motorMass;
            }
        } else {
            j.frequencyHz = c.p1, j.bias = c.p2, j.gamma = c.p3;
            if (j.frequencyHz > 0.0f) {
                K.GetInverse22(&j.mass);
                float32 invM = iA + iB;
                invM += j.gamma;
                j.mass.ez.z = invM != 0.0f ? 1.0f / invM : 0.0f;
            } else {
                K.GetSymInverse33(&j.mass);
            }
            return;
        }
    }
    j.enableMotor = ((c.bits >> 24) & 1) != 0;
    j.enableLimit = ((c.bits >> 25) & 1) != 0;
    j.limitState = b2LimitState((c.bits >> 26) & 3);
    j.fixedRotation = (iA + iB == 0.0f);
    j.motorSpeed = c.p1, j.maxMotorImpulse = c.p2, j.motorImpulse = c.p3;
}

template <class W> inline void rebuild_contact(const W &w, const CContact &c, b2ContactVelocityConstraint &vc) {
    vc.indexA = int32(c.bits & 255);
    vc.indexB = int32((c.bits >> 8) & 255);
    vc.pointCount = int32((c.bits >> 16) & 255);
    vc.invMassA = w.m[vc.indexA], vc.invMassB = w.m[vc.indexB], vc.invIA = w.i[vc.indexA], vc.invIB = w.i[vc.indexB];
    vc.normal = c.normal, vc.friction = c.friction, vc.tangentSpeed = c.tangentSpeed;
    float32 mA = vc.invMassA, mB = vc.invMassB, iA = vc.invIA, iB = vc.invIB;
    for (int32 k = 0; k < vc.pointCount; ++k) {
        b2VelocityConstraintPoint *vcp = vc.points + k;
        vcp->rA = c.p[k].rA, vcp->rB = c.p[k].rB, vcp->velocityBias = c.p[k].velocityBias;
        vcp->normalImpulse = c.p[k].normalImpulse, vcp->tangentImpulse = c.p[k].tangentImpulse;
        float32 rnA = b2Cross(vcp->rA, vc.normal);
        float32 rnB = b2Cross(vcp->rB, vc.normal);
        float32 kNormal = mA + mB + iA * rnA * rnA + iB * rnB * rnB;
        vcp->normalMass = kNormal > 0.0f ? 1.0f / kNormal : 0.0f;
        b2Vec2 tangent = b2Cross(vc.normal, 1.0f);
        float32 rtA = b2Cross(vcp->rA, tangent);
        float32 rtB = b2Cross(vcp->rB, tangent);
        float32 kTangent = mA + mB + iA * rtA * rtA + iB * rtB * rtB;
        vcp->tangentMass = kTangent > 0.0f ? 1.0f / kTangent : 0.0f;
    }
    // a stored pointCount of 2 means init found K safe to invert
    if (vc.pointCount == 2) {
        b2VelocityConstraintPoint *vcp1 = vc.points + 0;
        b2VelocityConstraintPoint *vcp2 = vc.points + 1;
        float32 rn1A = b2Cross(vcp1->rA, vc.normal);
        float32 rn1B = b2Cross(vcp1->rB, vc.normal);
        float32 rn2A = b2Cross(vcp2->rA, vc.normal);
        float32 rn2B = b2Cross(vcp2->rB, vc.normal);
        float32 k11 = mA + mB + iA * rn1A * rn1A + iB * rn1B * rn1B;
        float32 k22 = mA + mB + iA * rn2A * rn2A + iB * rn2B * rn2B;
        float32 k12 = mA + mB + iA * rn1A * rn2A + iB * rn1B * rn2B;
        vc.K.ex.Set(k11, k12);
        vc.K.ey.Set(k12, k22);
        vc.normalMass = vc.K.GetInverse();
    }
}

inline void solve_compact(CompactWorld &w) {
    for (int it = 0; it < w.iters; ++it) {
        for (int k = 0; k < w.nj; ++k) {
            CJoint &c = w.j[k];
            b2FlatJoint j;
            rebuild_joint(w, c, j);
            b2FlatSolveJoint(j, w.v);
            c.impulse = j.impulse;
            if (j.type != e_weldJoint) {
                c.p3 = j.motorImpulse;
            }
        }
        for (int k = 0; k < w.nc; ++k) {
            CContact &c = w.c[k];
            b2ContactVelocityConstraint vc;
            rebuild_contact(w, c, vc);
            b2FlatSolveContacts(&vc, 1, w.v);
            for (int32 p = 0; p < vc.pointCount; ++p) {
                c.p[p].normalImpulse = vc.points[p].normalImpulse, c.p[p].tangentImpulse = vc.points[p].tangentImpulse;
            }
        }
    }
}
