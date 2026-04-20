using System;
using HarmonyLib;
using UnityEngine;

namespace GOIRLPlugin
{
    [HarmonyPatch(typeof(PlayerControl), "FixedUpdate")]
    static class PatchPlayerControlFixedUpdate
    {
        static System.Reflection.FieldInfo _pauseInputTimer;
        static System.Reflection.FieldInfo _inputsToSkip;
        static System.Reflection.FieldInfo _mouseSnap;

        static void CacheFields()
        {
            if (_pauseInputTimer != null) return;
            var f = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
            _pauseInputTimer = typeof(PlayerControl).GetField("pauseInputTimer", f);
            _inputsToSkip    = typeof(PlayerControl).GetField("inputsToSkip",    f);
            _mouseSnap       = typeof(PlayerControl).GetField("mouseSnap",       f);
        }

        // clear pauseInputTimer and inputsToSkip first, or the guard zeroes our injected axes
        static void Prefix(PlayerControl __instance)
        {
            if (!GOIRLPlugin.ClientConnected) return;
            CacheFields();
            _pauseInputTimer?.SetValue(__instance, 0f);
            _inputsToSkip?.SetValue(__instance, 0);
            _mouseSnap?.SetValue(__instance, false);
        }

        // after physics steps, snapshot state and block until the trainer replies
        static void Postfix(PlayerControl __instance)
        {
            if (!GOIRLPlugin.ClientConnected) return;

            if (GOIRLPlugin.ResetRequested)
            {
                GOIRLPlugin.ResetRequested = false;
                DoReset(__instance);
                return;
            }

            var obs = new ObsData
            {
                px             = __instance.transform.position.x,
                py             = __instance.transform.position.y,
                hammer_angle   = __instance.hj.jointAngle,
                hammer_angvel  = __instance.hj.jointSpeed,
                hammer_ext     = __instance.sj.jointTranslation,
                hammer_ext_vel = __instance.sj.jointSpeed,
                game_time      = Time.time,
                done           = PatchOpenGift.Triggered,
            };

            var hammerRb = GetHammerRb();
            if (hammerRb != null)
            {
                obs.vx = hammerRb.velocity.x;
                obs.vy = hammerRb.velocity.y;
            }

            float prevMax = GOIRLPlugin.LatestObs?.max_height ?? obs.py;
            obs.max_height = Math.Max(prevMax, obs.py);
            PatchOpenGift.Triggered = false;

            GOIRLPlugin.LatestObs = obs;
            GOIRLPlugin.ObsReady  = true;

            while (!GOIRLPlugin.ActionReady)
                System.Threading.Thread.Sleep(0);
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
            catch { }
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
                Debug.LogWarning("[GOIRLPlugin] reset fallback: " + e.Message);
                var rb = instance.GetComponent<Rigidbody2D>();
                if (rb != null) { rb.velocity = Vector2.zero; rb.angularVelocity = 0f; }
                instance.transform.position = new Vector3(-44.292595f, -2.4218144f, 0f);
                instance.transform.rotation = Quaternion.identity;
            }

            GOIRLPlugin.LatestObs   = new ObsData { px = -44.292595f, py = -2.4218144f, game_time = Time.time };
            GOIRLPlugin.ObsReady    = true;
            GOIRLPlugin.ActionReady = false;
            PatchOpenGift.Triggered = false;
        }
    }

    // clear ActionReady after mouseY, which is always read second, so both axes see the action
    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new[] { typeof(string) })]
    static class PatchRewiredGetAxis
    {
        static bool Prefix(string actionName, ref float __result)
        {
            if (!GOIRLPlugin.ClientConnected) return true;
            if (!GOIRLPlugin.ActionReady)     return true;

            if (actionName == "mouseX") { __result = GOIRLPlugin.ActionDX; return false; }
            if (actionName == "mouseY")
            {
                __result = GOIRLPlugin.ActionDY;
                GOIRLPlugin.ActionReady = false;
                return false;
            }
            return true;
        }
    }

    // block the LockCursor coroutine while an agent is connected
    [HarmonyPatch(typeof(PlayerControl), "OnApplicationFocus")]
    static class PatchApplicationFocus
    {
        static bool Prefix() => !GOIRLPlugin.ClientConnected;
    }

    // force the cursor free each Update in case something re-locks it
    [HarmonyPatch(typeof(PlayerControl), "Update")]
    static class PatchCursorEveryFrame
    {
        static void Postfix()
        {
            if (!GOIRLPlugin.ClientConnected) return;
            if (Cursor.lockState != CursorLockMode.None) Cursor.lockState = CursorLockMode.None;
            if (!Cursor.visible) Cursor.visible = true;
        }
    }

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
