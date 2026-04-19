using System;
using HarmonyLib;
using UnityEngine;

namespace GOIRLPlugin
{
    // hook PlayerControl.FixedUpdate, where Rewired input is read and joints are driven
    [HarmonyPatch(typeof(PlayerControl), "FixedUpdate")]
    static class PatchPlayerControlFixedUpdate
    {
        static void Postfix(PlayerControl __instance)
        {
            // handle the reset before writing obs
            if (GOIRLPlugin.ResetRequested)
            {
                GOIRLPlugin.ResetRequested = false;
                DoReset(__instance);
                return;
            }

            // read physics state from the mapped fields
            var obs = new ObsData
            {
                px           = __instance.transform.position.x,
                py           = __instance.transform.position.y,
                hammer_angle = __instance.hj.jointAngle,
                hammer_angvel= __instance.hj.jointSpeed,
                hammer_ext   = __instance.sj.jointTranslation,
                hammer_ext_vel = __instance.sj.jointSpeed,
                game_time    = Time.time,
                done         = PatchOpenGift.Triggered,
            };

            // hammer linear velocity; Saviour.hammer is a Rigidbody2D
            var hammerRb = GetHammerRb();
            if (hammerRb != null)
            {
                obs.vx = hammerRb.velocity.x;
                obs.vy = hammerRb.velocity.y;
            }

            obs.max_height = Math.Max(GOIRLPlugin.LatestObs?.max_height ?? obs.py, obs.py);
            PatchOpenGift.Triggered = false;

            GOIRLPlugin.LatestObs = obs;
            GOIRLPlugin.ObsReady  = true;

            // hold this physics frame until the trainer sends an action
            int waited = 0;
            while (!GOIRLPlugin.ActionReady)
            {
                System.Threading.Thread.Sleep(0);
                if (++waited > 10000) break;
            }
            GOIRLPlugin.ActionReady = false;
        }

        static Rigidbody2D _hammerRb;
        static Rigidbody2D GetHammerRb()
        {
            if (_hammerRb != null) return _hammerRb;
            try
            {
                var field = AccessTools.Field(typeof(Saviour), "hammer");
                _hammerRb = field?.GetValue(null) as Rigidbody2D;
            }
            catch { /* retry next frame */ }
            return _hammerRb;
        }

        static void DoReset(PlayerControl instance)
        {
            try
            {
                var m = AccessTools.Method(typeof(Saviour), "ResetPlayerButNotDialogue");
                m?.Invoke(null, null);
            }
            catch (Exception e)
            {
                Debug.LogWarning("[GOIRLPlugin] Saviour.ResetPlayerButNotDialogue failed: " + e.Message);

                // fallback: reset physics to the known start position by hand
                var rb = instance.GetComponent<Rigidbody2D>();
                if (rb != null) { rb.velocity = Vector2.zero; rb.angularVelocity = 0f; }
                instance.transform.position = new Vector3(-44.292595f, -2.4218144f, 0f);
                instance.transform.rotation = Quaternion.identity;
            }

            GOIRLPlugin.LatestObs  = new ObsData { px = -44.292595f, py = -2.4218144f, game_time = Time.time };
            GOIRLPlugin.ObsReady   = true;
            GOIRLPlugin.ActionReady= false;
            PatchOpenGift.Triggered= false;
        }
    }

    // intercept Rewired.Player.GetAxis to inject the agent's mouse deltas into PlayerControl.FixedUpdate
    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new[] { typeof(string) })]
    static class PatchRewiredGetAxis
    {
        static bool Prefix(string actionName, ref float __result)
        {
            if (!GOIRLPlugin.ActionReady) return true;  // no agent connected, so pass through

            if (actionName == "mouseX") { __result = GOIRLPlugin.ActionDX; return false; }
            if (actionName == "mouseY") { __result = GOIRLPlugin.ActionDY; return false; }
            return true;
        }
    }

    // detect completion: OpenGift.OnCollisionEnter2D fires when Tip or PotCollider hits the gift
    [HarmonyPatch(typeof(OpenGift), "OnCollisionEnter2D")]
    static class PatchOpenGift
    {
        public static bool Triggered = false;

        static void Postfix(Collision2D coll)
        {
            if (coll.collider.name == "Tip" || coll.collider.name == "PotCollider")
                Triggered = true;
        }
    }
}