using System.IO;
using HarmonyLib;
using UnityEngine;

namespace Goi
{
    // Records what PlayerControl.FixedUpdate reads and writes, for the C++ controller gate; off unless op 'T' turns it on.
    // Per call, all f32 unless marked:
    //   in:  u8 loadFinished, u8 mouseSnap, u8 trackpad, i32 inputsToSkip, mouseSensitivity, pauseInputTimer,
    //        mouseVelocityAverage, oldAngle, deadzone, angleEpsilon, mouseInput xy, oldMouse xy, mw xy,
    //        fixedDeltaTime, mouseX, mouseY, tip.position xyz, hj.transform.position xyz, transform.position xyz,
    //        fakeCursorRB.position xy, hj.referenceAngle, hj.jointAngle, sj.reactionTorque
    //   calls made inside, each u8 tag then values: 'M' MovePosition xy, 'V' set_velocity xy, 'H' hj motor speed
    //        and max torque, 'S' sj motor speed and max force
    //   out: u8 'E', u8 mouseSnap, i32 inputsToSkip, pauseInputTimer, mouseVelocityAverage, oldAngle,
    //        mouseInput xy, oldMouse xy, mw xy
    // Side, a second stream of what other scripts do to physics, each u8 tag then values:
    //   'F'  a new frame starts (written when op 'S' arrives)
    //   'A'  a PotSounds or HammerCollisions FixedUpdate set a material: i64 Collider2D pointer, friction, bounciness
    //   'm'  MovePosition outside PlayerControl.FixedUpdate: i64 native Rigidbody2D pointer, xy
    //   'C'  a PotSounds or HammerCollisions collision message, on entry: u8 'P' or 'H', u8 'e', 's' or 'x',
    //        i64 collider, i64 otherCollider, relativeVelocity xy, i32 n, then per contact point xy, normal xy,
    //        relativeVelocity xy, separation, normalImpulse, tangentImpulse
    static class FrameLog
    {
        internal static MemoryStream Buffer;
        internal static BinaryWriter W;
        internal static MemoryStream SideBuffer;
        internal static BinaryWriter Side;
        static PlayerControl inside;

        internal static void V2(Vector2 v)
        {
            W.Write(v.x);
            W.Write(v.y);
        }

        static void V3(Vector3 v)
        {
            W.Write(v.x);
            W.Write(v.y);
            W.Write(v.z);
        }

        [HarmonyPatch(typeof(PlayerControl), "FixedUpdate")]
        static class FixedUpdatePatch
        {
            static void Prefix(PlayerControl __instance, bool ___mouseSnap, int ___inputsToSkip,
                               float ___mouseSensitivity, float ___pauseInputTimer, float ___mouseVelocityAverage,
                               float ___oldAngle, float ___angleEpsilon, Vector2 ___mouseInput, Vector2 ___oldMouse,
                               Vector2 ___mw, Rigidbody2D ___fakeCursorRB)
            {
                if (W == null)
                {
                    return;
                }
                var pc = __instance;
                inside = pc;
                W.Write(pc.loadFinished);
                W.Write(___mouseSnap);
                W.Write(pc.trackpad);
                W.Write(___inputsToSkip);
                W.Write(___mouseSensitivity);
                W.Write(___pauseInputTimer);
                W.Write(___mouseVelocityAverage);
                W.Write(___oldAngle);
                W.Write(pc.deadzone);
                W.Write(___angleEpsilon);
                V2(___mouseInput);
                V2(___oldMouse);
                V2(___mw);
                W.Write(Time.fixedDeltaTime);
                W.Write(Stepper.Dx);
                W.Write(Stepper.Dy);
                V3(pc.tip.position);
                V3(pc.hj.transform.position);
                V3(pc.transform.position);
                V2(___fakeCursorRB.position);
                W.Write(pc.hj.referenceAngle);
                W.Write(pc.hj.jointAngle);
                W.Write(pc.sj.reactionTorque);
            }

            static void Postfix(bool ___mouseSnap, int ___inputsToSkip, float ___pauseInputTimer,
                                float ___mouseVelocityAverage, float ___oldAngle, Vector2 ___mouseInput,
                                Vector2 ___oldMouse, Vector2 ___mw)
            {
                if (W == null)
                {
                    return;
                }
                inside = null;
                W.Write((byte)'E');
                W.Write(___mouseSnap);
                W.Write(___inputsToSkip);
                W.Write(___pauseInputTimer);
                W.Write(___mouseVelocityAverage);
                W.Write(___oldAngle);
                V2(___mouseInput);
                V2(___oldMouse);
                V2(___mw);
            }
        }

        [HarmonyPatch(typeof(Rigidbody2D), nameof(Rigidbody2D.MovePosition))]
        static class MovePositionPatch
        {
            static void Prefix(Rigidbody2D __instance, Vector2 __0)
            {
                if (W != null && inside != null)
                {
                    W.Write((byte)'M');
                    V2(__0);
                }
                else if (Side != null)
                {
                    Side.Write((byte)'m');
                    Side.Write(Stepper.Native(__instance));
                    Side.Write(__0.x);
                    Side.Write(__0.y);
                }
            }
        }

        static void Material(Collider2D c)
        {
            if (Side != null)
            {
                Side.Write((byte)'A');
                Side.Write(Stepper.Native(c));
                Side.Write(c.friction);
                Side.Write(c.bounciness);
            }
        }

        [HarmonyPatch(typeof(PotSounds), "FixedUpdate")]
        static class PotMaterialPatch
        {
            static void Postfix(PolygonCollider2D ___bottomCol)
            {
                Material(___bottomCol);
            }
        }

        [HarmonyPatch(typeof(HammerCollisions), "FixedUpdate")]
        static class HammerMaterialPatch
        {
            static void Postfix(Collider2D ___myCollider)
            {
                Material(___myCollider);
            }
        }

        static void Contact(byte script, byte kind, Collision2D c)
        {
            if (Side == null)
            {
                return;
            }
            Side.Write((byte)'C');
            Side.Write(script);
            Side.Write(kind);
            Side.Write(Stepper.Native(c.collider));
            Side.Write(Stepper.Native(c.otherCollider));
            Side.Write(c.relativeVelocity.x);
            Side.Write(c.relativeVelocity.y);
            ContactPoint2D[] cs = c.contacts;
            Side.Write(cs.Length);
            foreach (ContactPoint2D p in cs)
            {
                foreach (float f in new[] { p.point.x, p.point.y, p.normal.x, p.normal.y, p.relativeVelocity.x,
                                            p.relativeVelocity.y, p.separation, p.normalImpulse, p.tangentImpulse })
                {
                    Side.Write(f);
                }
            }
        }

        [HarmonyPatch(typeof(PotSounds), "OnCollisionEnter2D")]
        static class PotEnterPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'P', (byte)'e', coll);
            }
        }

        [HarmonyPatch(typeof(PotSounds), "OnCollisionStay2D")]
        static class PotStayPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'P', (byte)'s', coll);
            }
        }

        [HarmonyPatch(typeof(PotSounds), "OnCollisionExit2D")]
        static class PotExitPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'P', (byte)'x', coll);
            }
        }

        [HarmonyPatch(typeof(HammerCollisions), "OnCollisionEnter2D")]
        static class HammerEnterPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'H', (byte)'e', coll);
            }
        }

        [HarmonyPatch(typeof(HammerCollisions), "OnCollisionStay2D")]
        static class HammerStayPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'H', (byte)'s', coll);
            }
        }

        [HarmonyPatch(typeof(HammerCollisions), "OnCollisionExit2D")]
        static class HammerExitPatch
        {
            static void Prefix(Collision2D coll)
            {
                Contact((byte)'H', (byte)'x', coll);
            }
        }

        [HarmonyPatch(typeof(Rigidbody2D), "set_velocity")]
        static class SetVelocityPatch
        {
            static void Prefix(Vector2 __0)
            {
                if (W != null && inside != null)
                {
                    W.Write((byte)'V');
                    V2(__0);
                }
            }
        }

        [HarmonyPatch(typeof(HingeJoint2D), "set_motor")]
        static class HingeMotorPatch
        {
            static void Prefix(JointMotor2D __0)
            {
                if (W != null && inside != null)
                {
                    W.Write((byte)'H');
                    W.Write(__0.motorSpeed);
                    W.Write(__0.maxMotorTorque);
                }
            }
        }

        [HarmonyPatch(typeof(SliderJoint2D), "set_motor")]
        static class SliderMotorPatch
        {
            static void Prefix(JointMotor2D __0)
            {
                if (W != null && inside != null)
                {
                    W.Write((byte)'S');
                    W.Write(__0.motorSpeed);
                    W.Write(__0.maxMotorTorque);
                }
            }
        }
    }
}
