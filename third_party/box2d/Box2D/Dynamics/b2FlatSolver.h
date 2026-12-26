/*
* Copyright (c) 2006-2011 Erin Catto http://www.box2d.org
*
* This software is provided 'as-is', without any express or implied
* warranty.  In no event will the authors be held liable for any damages
* arising from the use of this software.
* Permission is granted to anyone to use this software for any purpose,
* including commercial applications, and to alter it and redistribute it
* freely, subject to the following restrictions:
* 1. The origin of this software must not be misrepresented; you must not
* claim that you wrote the original software. If you use this software
* in a product, an acknowledgment in the product documentation would be
* appreciated but is not required.
* 2. Altered source versions must be plainly marked as such, and must not be
* misrepresented as being the original software.
* 3. This notice may not be removed or altered from any source distribution.
*/

#ifndef B2_FLAT_SOLVER_H
#define B2_FLAT_SOLVER_H

// goi: derived from Box2D 2.3.0, not an original Box2D file
// velocity iterations over plain data with no virtual calls, so one body of code serves the CPU, SIMD and GPU
// every expression keeps the order of the stock b2*Joint and b2ContactSolver code, which keeps results bit for bit

#include <Box2D/Dynamics/Contacts/b2ContactSolver.h>
#include <Box2D/Dynamics/Joints/b2Joint.h>
#include <Box2D/Dynamics/b2TimeStep.h>

// Mass: b2Mat33, or a type that keeps its determinants between iterations
template <class Mass> struct b2FlatJointOf
{
	b2JointType type;
	int32 indexA, indexB;
	float32 mA, mB, iA, iB;
	bool enableMotor, enableLimit, fixedRotation;
	b2LimitState limitState;
	float32 motorSpeed, motorMass, maxMotorImpulse, motorImpulse;
	b2Vec3 impulse;
	Mass mass; // revolute and weld m_mass, prismatic m_K
	b2Vec2 rA, rB; // revolute and weld
	b2Vec2 axis, perp; // prismatic
	float32 a1, a2, s1, s2; // prismatic
	float32 frequencyHz, bias, gamma; // weld
};
using b2FlatJoint = b2FlatJointOf<b2Mat33>;

template <class Mass> inline void b2FlatSolveRevolute(b2FlatJointOf<Mass>& j, b2Velocity* velocities)
{
	b2Vec2 vA = velocities[j.indexA].v;
	float32 wA = velocities[j.indexA].w;
	b2Vec2 vB = velocities[j.indexB].v;
	float32 wB = velocities[j.indexB].w;
	float32 mA = j.mA, mB = j.mB;
	float32 iA = j.iA, iB = j.iB;

	if (j.enableMotor && j.limitState != e_equalLimits && j.fixedRotation == false)
	{
		float32 Cdot = wB - wA - j.motorSpeed;
		float32 impulse = -j.motorMass * Cdot;
		float32 oldImpulse = j.motorImpulse;
		j.motorImpulse = b2Clamp(j.motorImpulse + impulse, -j.maxMotorImpulse, j.maxMotorImpulse);
		impulse = j.motorImpulse - oldImpulse;
		wA -= iA * impulse;
		wB += iB * impulse;
	}

	if (j.enableLimit && j.limitState != e_inactiveLimit && j.fixedRotation == false)
	{
		b2Vec2 Cdot1 = vB + b2Cross(wB, j.rB) - vA - b2Cross(wA, j.rA);
		float32 Cdot2 = wB - wA;
		b2Vec3 Cdot(Cdot1.x, Cdot1.y, Cdot2);
		b2Vec3 impulse = -j.mass.Solve33(Cdot);

		bool reduce = (j.limitState == e_atLowerLimit && j.impulse.z + impulse.z < 0.0f) ||
			(j.limitState == e_atUpperLimit && j.impulse.z + impulse.z > 0.0f);
		if (reduce)
		{
			b2Vec2 rhs = -Cdot1 + j.impulse.z * b2Vec2(j.mass.ez.x, j.mass.ez.y);
			b2Vec2 reduced = j.mass.Solve22(rhs);
			impulse.x = reduced.x;
			impulse.y = reduced.y;
			impulse.z = -j.impulse.z;
			j.impulse.x += reduced.x;
			j.impulse.y += reduced.y;
			j.impulse.z = 0.0f;
		}
		else
		{
			j.impulse += impulse;
		}

		b2Vec2 P(impulse.x, impulse.y);
		vA -= mA * P;
		wA -= iA * (b2Cross(j.rA, P) + impulse.z);
		vB += mB * P;
		wB += iB * (b2Cross(j.rB, P) + impulse.z);
	}
	else
	{
		b2Vec2 Cdot = vB + b2Cross(wB, j.rB) - vA - b2Cross(wA, j.rA);
		b2Vec2 impulse = j.mass.Solve22(-Cdot);
		j.impulse.x += impulse.x;
		j.impulse.y += impulse.y;
		vA -= mA * impulse;
		wA -= iA * b2Cross(j.rA, impulse);
		vB += mB * impulse;
		wB += iB * b2Cross(j.rB, impulse);
	}

	velocities[j.indexA].v = vA;
	velocities[j.indexA].w = wA;
	velocities[j.indexB].v = vB;
	velocities[j.indexB].w = wB;
}

template <class Mass> inline void b2FlatSolvePrismatic(b2FlatJointOf<Mass>& j, b2Velocity* velocities)
{
	b2Vec2 vA = velocities[j.indexA].v;
	float32 wA = velocities[j.indexA].w;
	b2Vec2 vB = velocities[j.indexB].v;
	float32 wB = velocities[j.indexB].w;
	float32 mA = j.mA, mB = j.mB;
	float32 iA = j.iA, iB = j.iB;

	if (j.enableMotor && j.limitState != e_equalLimits)
	{
		float32 Cdot = b2Dot(j.axis, vB - vA) + j.a2 * wB - j.a1 * wA;
		float32 impulse = j.motorMass * (j.motorSpeed - Cdot);
		float32 oldImpulse = j.motorImpulse;
		j.motorImpulse = b2Clamp(j.motorImpulse + impulse, -j.maxMotorImpulse, j.maxMotorImpulse);
		impulse = j.motorImpulse - oldImpulse;
		b2Vec2 P = impulse * j.axis;
		float32 LA = impulse * j.a1;
		float32 LB = impulse * j.a2;
		vA -= mA * P;
		wA -= iA * LA;
		vB += mB * P;
		wB += iB * LB;
	}

	b2Vec2 Cdot1;
	Cdot1.x = b2Dot(j.perp, vB - vA) + j.s2 * wB - j.s1 * wA;
	Cdot1.y = wB - wA;

	if (j.enableLimit && j.limitState != e_inactiveLimit)
	{
		float32 Cdot2;
		Cdot2 = b2Dot(j.axis, vB - vA) + j.a2 * wB - j.a1 * wA;
		b2Vec3 Cdot(Cdot1.x, Cdot1.y, Cdot2);
		b2Vec3 f1 = j.impulse;
		b2Vec3 df = j.mass.Solve33(-Cdot);
		j.impulse += df;
		if (j.limitState == e_atLowerLimit)
		{
			j.impulse.z = b2Max(j.impulse.z, 0.0f);
		}
		else if (j.limitState == e_atUpperLimit)
		{
			j.impulse.z = b2Min(j.impulse.z, 0.0f);
		}
		b2Vec2 b = -Cdot1 - (j.impulse.z - f1.z) * b2Vec2(j.mass.ez.x, j.mass.ez.y);
		b2Vec2 f2r = j.mass.Solve22(b) + b2Vec2(f1.x, f1.y);
		j.impulse.x = f2r.x;
		j.impulse.y = f2r.y;
		df = j.impulse - f1;
		b2Vec2 P = df.x * j.perp + df.z * j.axis;
		float32 LA = df.x * j.s1 + df.y + df.z * j.a1;
		float32 LB = df.x * j.s2 + df.y + df.z * j.a2;
		vA -= mA * P;
		wA -= iA * LA;
		vB += mB * P;
		wB += iB * LB;
	}
	else
	{
		b2Vec2 df = j.mass.Solve22(-Cdot1);
		j.impulse.x += df.x;
		j.impulse.y += df.y;
		b2Vec2 P = df.x * j.perp;
		float32 LA = df.x * j.s1 + df.y;
		float32 LB = df.x * j.s2 + df.y;
		vA -= mA * P;
		wA -= iA * LA;
		vB += mB * P;
		wB += iB * LB;
	}

	velocities[j.indexA].v = vA;
	velocities[j.indexA].w = wA;
	velocities[j.indexB].v = vB;
	velocities[j.indexB].w = wB;
}

template <class Mass> inline void b2FlatSolveWeld(b2FlatJointOf<Mass>& j, b2Velocity* velocities)
{
	b2Vec2 vA = velocities[j.indexA].v;
	float32 wA = velocities[j.indexA].w;
	b2Vec2 vB = velocities[j.indexB].v;
	float32 wB = velocities[j.indexB].w;
	float32 mA = j.mA, mB = j.mB;
	float32 iA = j.iA, iB = j.iB;

	if (j.frequencyHz > 0.0f)
	{
		float32 Cdot2 = wB - wA;
		float32 impulse2 = -j.mass.ez.z * (Cdot2 + j.bias + j.gamma * j.impulse.z);
		j.impulse.z += impulse2;
		wA -= iA * impulse2;
		wB += iB * impulse2;
		b2Vec2 Cdot1 = vB + b2Cross(wB, j.rB) - vA - b2Cross(wA, j.rA);
		b2Vec2 impulse1 = -b2Mul22(j.mass, Cdot1);
		j.impulse.x += impulse1.x;
		j.impulse.y += impulse1.y;
		b2Vec2 P = impulse1;
		vA -= mA * P;
		wA -= iA * b2Cross(j.rA, P);
		vB += mB * P;
		wB += iB * b2Cross(j.rB, P);
	}
	else
	{
		b2Vec2 Cdot1 = vB + b2Cross(wB, j.rB) - vA - b2Cross(wA, j.rA);
		float32 Cdot2 = wB - wA;
		b2Vec3 Cdot(Cdot1.x, Cdot1.y, Cdot2);
		b2Vec3 impulse = -b2Mul(j.mass, Cdot);
		j.impulse += impulse;
		b2Vec2 P(impulse.x, impulse.y);
		vA -= mA * P;
		wA -= iA * (b2Cross(j.rA, P) + impulse.z);
		vB += mB * P;
		wB += iB * (b2Cross(j.rB, P) + impulse.z);
	}

	velocities[j.indexA].v = vA;
	velocities[j.indexA].w = wA;
	velocities[j.indexB].v = vB;
	velocities[j.indexB].w = wB;
}

template <class Mass> inline void b2FlatSolveJoint(b2FlatJointOf<Mass>& j, b2Velocity* velocities)
{
	switch (j.type)
	{
	case e_revoluteJoint: b2FlatSolveRevolute(j, velocities); break;
	case e_prismaticJoint: b2FlatSolvePrismatic(j, velocities); break;
	default: b2FlatSolveWeld(j, velocities); break;
	}
}

// applies the impulses of the two contact points at once, as each branch of the block solver does
inline void b2FlatApplyNormal(const b2ContactVelocityConstraint& vc, const b2Vec2& d, b2Vec2& vA, float32& wA,
	b2Vec2& vB, float32& wB)
{
	const b2VelocityConstraintPoint* cp1 = vc.points + 0;
	const b2VelocityConstraintPoint* cp2 = vc.points + 1;
	b2Vec2 P1 = d.x * vc.normal;
	b2Vec2 P2 = d.y * vc.normal;
	vA -= vc.invMassA * (P1 + P2);
	wA -= vc.invIA * (b2Cross(cp1->rA, P1) + b2Cross(cp2->rA, P2));
	vB += vc.invMassB * (P1 + P2);
	wB += vc.invIB * (b2Cross(cp1->rB, P1) + b2Cross(cp2->rB, P2));
}

inline void b2FlatSolveContacts(b2ContactVelocityConstraint* constraints, int32 count, b2Velocity* velocities)
{
	for (int32 i = 0; i < count; ++i)
	{
		b2ContactVelocityConstraint* vc = constraints + i;

		int32 indexA = vc->indexA;
		int32 indexB = vc->indexB;
		float32 mA = vc->invMassA;
		float32 iA = vc->invIA;
		float32 mB = vc->invMassB;
		float32 iB = vc->invIB;
		int32 pointCount = vc->pointCount;

		b2Vec2 vA = velocities[indexA].v;
		float32 wA = velocities[indexA].w;
		b2Vec2 vB = velocities[indexB].v;
		float32 wB = velocities[indexB].w;

		b2Vec2 normal = vc->normal;
		b2Vec2 tangent = b2Cross(normal, 1.0f);
		float32 friction = vc->friction;

		b2Assert(pointCount == 1 || pointCount == 2);

		// tangent constraints first, since non-penetration matters more than friction
		for (int32 j = 0; j < pointCount; ++j)
		{
			b2VelocityConstraintPoint* vcp = vc->points + j;
			b2Vec2 dv = vB + b2Cross(wB, vcp->rB) - vA - b2Cross(wA, vcp->rA);
			float32 vt = b2Dot(dv, tangent) - vc->tangentSpeed;
			float32 lambda = vcp->tangentMass * (-vt);
			float32 maxFriction = friction * vcp->normalImpulse;
			float32 newImpulse = b2Clamp(vcp->tangentImpulse + lambda, -maxFriction, maxFriction);
			lambda = newImpulse - vcp->tangentImpulse;
			vcp->tangentImpulse = newImpulse;
			b2Vec2 P = lambda * tangent;
			vA -= mA * P;
			wA -= iA * b2Cross(vcp->rA, P);
			vB += mB * P;
			wB += iB * b2Cross(vcp->rB, P);
		}

		if (vc->pointCount == 1)
		{
			b2VelocityConstraintPoint* vcp = vc->points + 0;
			b2Vec2 dv = vB + b2Cross(wB, vcp->rB) - vA - b2Cross(wA, vcp->rA);
			float32 vn = b2Dot(dv, normal);
			float32 lambda = -vcp->normalMass * (vn - vcp->velocityBias);
			float32 newImpulse = b2Max(vcp->normalImpulse + lambda, 0.0f);
			lambda = newImpulse - vcp->normalImpulse;
			vcp->normalImpulse = newImpulse;
			b2Vec2 P = lambda * normal;
			vA -= mA * P;
			wA -= iA * b2Cross(vcp->rA, P);
			vB += mB * P;
			wB += iB * b2Cross(vcp->rB, P);
		}
		else
		{
			// block solver: try each of the four complementarity cases in the stock order
			b2VelocityConstraintPoint* cp1 = vc->points + 0;
			b2VelocityConstraintPoint* cp2 = vc->points + 1;
			b2Vec2 a(cp1->normalImpulse, cp2->normalImpulse);
			b2Assert(a.x >= 0.0f && a.y >= 0.0f);

			b2Vec2 dv1 = vB + b2Cross(wB, cp1->rB) - vA - b2Cross(wA, cp1->rA);
			b2Vec2 dv2 = vB + b2Cross(wB, cp2->rB) - vA - b2Cross(wA, cp2->rA);
			float32 vn1 = b2Dot(dv1, normal);
			float32 vn2 = b2Dot(dv2, normal);
			b2Vec2 b;
			b.x = vn1 - cp1->velocityBias;
			b.y = vn2 - cp2->velocityBias;
			b -= b2Mul(vc->K, a);

			b2Vec2 x = -b2Mul(vc->normalMass, b);
			bool solved = x.x >= 0.0f && x.y >= 0.0f;
			if (!solved)
			{
				x.x = -cp1->normalMass * b.x;
				x.y = 0.0f;
				vn2 = vc->K.ex.y * x.x + b.y;
				solved = x.x >= 0.0f && vn2 >= 0.0f;
			}
			if (!solved)
			{
				x.x = 0.0f;
				x.y = -cp2->normalMass * b.y;
				vn1 = vc->K.ey.x * x.y + b.x;
				solved = x.y >= 0.0f && vn1 >= 0.0f;
			}
			if (!solved)
			{
				x.x = 0.0f;
				x.y = 0.0f;
				solved = b.x >= 0.0f && b.y >= 0.0f;
			}
			if (solved)
			{
				b2FlatApplyNormal(*vc, x - a, vA, wA, vB, wB);
				cp1->normalImpulse = x.x;
				cp2->normalImpulse = x.y;
			}
		}

		velocities[indexA].v = vA;
		velocities[indexA].w = wA;
		velocities[indexB].v = vB;
		velocities[indexB].w = wB;
	}
}

#endif
