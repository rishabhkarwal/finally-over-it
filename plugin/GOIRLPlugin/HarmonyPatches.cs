using System;
using System.IO;
using BepInEx;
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

        // passive recording state
        static StreamWriter _log;
        static float _lastPy    = float.MaxValue;
        static float _lastAngle = float.MaxValue;
        static float _lastExt   = float.MaxValue;

        static void CacheFields()
        {
            if (_pauseInputTimer != null) return;
            var f = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
            _pauseInputTimer = typeof(PlayerControl).GetField("pauseInputTimer", f);
            _inputsToSkip    = typeof(PlayerControl).GetField("inputsToSkip",    f);
            _mouseSnap       = typeof(PlayerControl).GetField("mouseSnap",       f);
        }

        static void OpenLog()
        {
            if (_log != null) return;
            string path = Path.Combine(Paths.BepInExRootPath, "record.log");
            _log = new StreamWriter(path, append: false) { AutoFlush = true };
            _log.WriteLine("# t  px  py  angle  angvel  ext");
        }

        static void MaybeRecord(PlayerControl instance)
        {
            OpenLog();
            float py    = instance.transform.position.y;
            float angle = instance.hj.jointAngle;
            float ext   = instance.sj.jointTranslation;

            bool moved = Math.Abs(py - _lastPy)       > 0.01f
                      || Math.Abs(angle - _lastAngle)  > 0.5f
                      || Math.Abs(ext   - _lastExt)    > 0.005f;

            if (!moved) return;

            _lastPy    = py;
            _lastAngle = angle;
            _lastExt   = ext;

            float px     = instance.transform.position.x;
            float angvel = instance.hj.jointSpeed;
            float t      = Time.time;
            _log.WriteLine($"{t:F2} {px:F3} {py:F3} {angle:F1} {angvel:F1} {ext:F3}");
        }

        static void Prefix(PlayerControl __instance)
        {
            if (!GOIRLPlugin.ClientConnected) return;
            CacheFields();

            // let pauseInputTimer count down during settle so the game's snap guard keeps the cursor on the tip
            if (_settleFrames > 0) return;

            _pauseInputTimer?.SetValue(__instance, 0f);
            _inputsToSkip?.SetValue(__instance, 0);
            _mouseSnap?.SetValue(__instance, false);
        }

        static void Postfix(PlayerControl __instance)
        {
            if (!GOIRLPlugin.ClientConnected)
            {
                MaybeRecord(__instance);
                return;
            }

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

            // re-enable the hammer collider after settle
            if (_settleFrames == 1 && _hammerCollider != null)
                _hammerCollider.enabled = true;

            GOIRLPlugin.LatestObs = obs;
            GOIRLPlugin.ObsReady  = true;

            while (!GOIRLPlugin.ActionReady)
                System.Threading.Thread.Sleep(0);
        }

        static Rigidbody2D       _hammerRb;
        static PolygonCollider2D _hammerCollider;
        internal static int      _settleFrames = 0;
        const    int             SETTLE_FRAMES = 300;

        static void CacheHammerCollider(PlayerControl instance)
        {
            if (_hammerCollider != null) return;
            var f = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
            _hammerCollider = typeof(PlayerControl).GetField("hammerCollider", f)?.GetValue(instance) as PolygonCollider2D;
        }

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
            var f = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;

            // clear ghostedCols before the reset so collisions are re-evaluated
            try
            {
                var hammerCol   = typeof(PlayerControl).GetField("hammerCollider", f)?.GetValue(instance) as PolygonCollider2D;
                var ghostedCols = typeof(PlayerControl).GetField("ghostedCols",    f)?.GetValue(instance) as System.Collections.Generic.List<Collider2D>;
                if (hammerCol != null && ghostedCols != null)
                {
                    foreach (var col in ghostedCols)
                        if (col != null) Physics2D.IgnoreCollision(hammerCol, col, false);
                    ghostedCols.Clear();
                }
            }
            catch (Exception e) { Debug.LogWarning("[GOIRLPlugin] ghostedCols clear: " + e.Message); }

            // call the game's reset
            try
            {
                AccessTools.Method(typeof(Saviour), "ResetPlayerButNotDialogue")?.Invoke(null, null);
            }
            catch (Exception e)
            {
                Debug.LogWarning("[GOIRLPlugin] reset fallback: " + e.Message);
                instance.transform.position = new Vector3(-44.292595f, -2.4218144f, 0f);
            }

            // sync the broadphase now, or colliders lag a step and the hammer tunnels on the first frame
            Physics2D.SyncTransforms();

            // zero cursor velocity, which Load() leaves behind and which drags the hammer
            try
            {
                var saviourInst = UnityEngine.Object.FindObjectOfType<Saviour>();
                var cursorRb = AccessTools.Field(typeof(Saviour), "cursor")?.GetValue(saviourInst) as Rigidbody2D;
                if (cursorRb != null) { cursorRb.velocity = Vector2.zero; cursorRb.angularVelocity = 0f; }
            }
            catch (Exception e) { Debug.LogWarning("[GOIRLPlugin] cursor velocity zero: " + e.Message); }

            // re-arm pauseInputTimer so the game snaps the cursor to the tip for the settle window
            CacheFields();
            _pauseInputTimer?.SetValue(instance, 2f);

            // zero motor state carried from the last episode
            typeof(PlayerControl).GetField("mouseInput",           f)?.SetValue(instance, Vector2.zero);
            typeof(PlayerControl).GetField("oldMouse",             f)?.SetValue(instance, Vector2.zero);
            typeof(PlayerControl).GetField("mouseVelocityAverage", f)?.SetValue(instance, 0f);

            // disable the collider so the hammer can't stick in geometry during settle
            CacheHammerCollider(instance);
            if (_hammerCollider != null) _hammerCollider.enabled = false;

            _settleFrames = SETTLE_FRAMES;

            GOIRLPlugin.LatestObs   = new ObsData { px = -44.292595f, py = -2.4218144f, game_time = Time.time };
            GOIRLPlugin.ObsReady    = true;
            GOIRLPlugin.ActionReady = false;
            PatchOpenGift.Triggered = false;
        }
    }

    // loader patches drive the menu to in-game transition over TCP

    // when safeToClick, loadFinished and StartRequested are all set, call StartGame directly
    [HarmonyPatch(typeof(Loader), "Update")]
    static class PatchLoaderUpdate
    {
        static readonly System.Reflection.BindingFlags F =
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;

        static void Postfix(Loader __instance)
        {
            if (!GOIRLPlugin.StartRequested) return;

            bool safe   = (bool)(typeof(Loader).GetField("safeToClick",  F)?.GetValue(__instance) ?? false);
            bool loaded = (bool)(typeof(Loader).GetField("loadFinished", F)?.GetValue(__instance) ?? false);

            if (!safe || !loaded) return;  // intro still running, so try next frame

            GOIRLPlugin.StartRequested = false;
            __instance.StartGame();  // deletes saves and triggers ContinueGame, which loads the scene
        }
    }

    // PlayerControl.Start means the gameplay scene is live; push a first obs to unblock HandleClient
    [HarmonyPatch(typeof(PlayerControl), "Start")]
    static class PatchPlayerControlStart
    {
        static void Postfix()
        {
            GOIRLPlugin.InGame     = true;
            GOIRLPlugin.LatestObs  = new ObsData { px = -44.292595f, py = -2.4218144f, game_time = Time.time };
            GOIRLPlugin.ObsReady   = true;
        }
    }

    // input patches

    // clear ActionReady after mouseY, which is always read second, so both axes see the action
    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new[] { typeof(string) })]
    static class PatchRewiredGetAxis
    {
        static bool Prefix(string actionName, ref float __result)
        {
            if (!GOIRLPlugin.ClientConnected) return true;

            // during settle push the hammer up and leave ActionReady alone
            if (PatchPlayerControlFixedUpdate._settleFrames > 0)
            {
                if (actionName == "mouseX") { __result =  0f; return false; }
                if (actionName == "mouseY") { __result = 30f; PatchPlayerControlFixedUpdate._settleFrames--; return false; }
                return true;
            }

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

    // keep the cursor free either way
    [HarmonyPatch(typeof(PlayerControl), "Update")]
    static class PatchCursorEveryFrame
    {
        static void Postfix()
        {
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