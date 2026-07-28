using System;
using System.Reflection;
using UnityEngine;

namespace GOIRLPlugin
{
    // unattended TAS playback: call NewStartPlayback once and never StopPlayback, so replay needs no held key or focus
    // RewindController exists only in the record build's DLL, so it is reached through reflection
    // gated on BepInEx/autoplay.txt so human sessions are never hijacked
    internal static class AutoPlay
    {
        private static bool _enabled;
        private static bool _checkedMarker;
        private static bool _started;
        private static bool _doneLogged;
        private static bool _wasPlaying;

        private static UnityEngine.Object _rc;      // the RewindController instance
        private static MethodInfo         _startMethod;
        private static FieldInfo          _playBackField;

        // the record build stops at the Loader menu, so call ContinueGame once safeToClick is set
        private static bool _menuAdvanced;
        private static FieldInfo  _safeToClickField;
        private static FieldInfo  _loadFinishedField;
        private static MethodInfo _continueMethod;

        private static int _frames;

        // called every Update; a no-op until the marker exists and InGame is set
        internal static void Tick()
        {
            if (!_checkedMarker)
            {
                _checkedMarker = true;
                try
                {
                    _enabled = System.IO.File.Exists(
                        System.IO.Path.Combine(BepInEx.Paths.BepInExRootPath, "autoplay.txt"));
                }
                catch { _enabled = false; }
                if (_enabled)
                    GOIRLPlugin.Log.LogInfo("AUTOPLAY: enabled (autoplay.txt present)");
            }
            if (!_enabled) return;

            // menu phase: get from the Loader menu into the level
            if (!GOIRLPlugin.InGame)
            {
                AdvanceMenu();
                return;
            }

            if (!_started)
            {
                // wait ~5 s after load: early hitches drop frames, and a dropped frame shows as a teleport in record.log
                if (_frames++ < 300) return;
                if (_frames == 301)
                    GOIRLPlugin.Log.LogInfo("AUTOPLAY: settle window elapsed (~5s) — starting playback");
                TryStart();
                return;
            }

            WatchForCompletion();
        }

        // call ContinueGame like the CONTINUE button does, keeping the game's own load path
        private static void AdvanceMenu()
        {
            if (_menuAdvanced) return;
            try
            {
                Type t = null;
                foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                {
                    t = asm.GetType("Loader", false);
                    if (t != null) break;
                }
                if (t == null) return; // not on the menu scene yet

                var loader = UnityEngine.Object.FindObjectOfType(t);
                if (loader == null) return;

                if (_safeToClickField == null)
                    _safeToClickField = t.GetField("safeToClick",
                        BindingFlags.NonPublic | BindingFlags.Instance);
                if (_loadFinishedField == null)
                    _loadFinishedField = t.GetField("loadFinished",
                        BindingFlags.NonPublic | BindingFlags.Instance);
                if (_continueMethod == null)
                    _continueMethod = t.GetMethod("ContinueGame",
                        BindingFlags.Public | BindingFlags.Instance);
                if (_safeToClickField == null || _loadFinishedField == null || _continueMethod == null)
                {
                    GOIRLPlugin.Log.LogError("AUTOPLAY: Loader.safeToClick/loadFinished/ContinueGame not found");
                    _enabled = false;
                    return;
                }

                // ContinueGame returns early unless both safeToClick and loadFinished are set, so wait for both
                bool safe = (bool)_safeToClickField.GetValue(loader);
                bool loaded = (bool)_loadFinishedField.GetValue(loader);
                if (!safe || !loaded)
                {
                    if ((_frames % 120) == 0)
                        GOIRLPlugin.Log.LogInfo(
                            "AUTOPLAY: at menu, waiting (safeToClick=" + safe +
                            " loadFinished=" + loaded + ")");
                    _frames++;
                    return;
                }

                // clear the continue save first, or a saved summit forces a rewind burst that corrupts the run's start
                PlayerPrefs.DeleteKey("NumSaves");
                PlayerPrefs.DeleteKey("SaveGame0");
                PlayerPrefs.DeleteKey("SaveGame1");
                PlayerPrefs.Save();

                _continueMethod.Invoke(loader, null);
                _menuAdvanced = true;
                GOIRLPlugin.Log.LogInfo("AUTOPLAY_MENU: continue-save cleared; ContinueGame() invoked -> loading level at spawn");
            }
            catch (Exception e)
            {
                GOIRLPlugin.Log.LogError("AUTOPLAY: menu advance failed: " + e);
                _enabled = false;
            }
        }

        private static void TryStart()
        {
            try
            {
                if (_rc == null)
                {
                    var t = FindRewindControllerType();
                    if (t == null)
                    {
                        // type not loaded yet or wrong build: log once and keep trying
                        if ((_frames % 120) == 0)
                            GOIRLPlugin.Log.LogWarning("AUTOPLAY: RewindController type not found yet");
                        return;
                    }
                    _rc = UnityEngine.Object.FindObjectOfType(t);
                    if (_rc == null)
                    {
                        if ((_frames % 120) == 0)
                            GOIRLPlugin.Log.LogWarning("AUTOPLAY: no RewindController instance yet");
                        return;
                    }
                    _startMethod   = t.GetMethod("NewStartPlayback",
                        BindingFlags.Public | BindingFlags.Instance);
                    _playBackField = t.GetField("playBack",
                        BindingFlags.Public | BindingFlags.Instance);
                    if (_startMethod == null || _playBackField == null)
                    {
                        GOIRLPlugin.Log.LogError("AUTOPLAY: NewStartPlayback/playBack not found on RewindController — aborting autoplay");
                        _enabled = false;
                        return;
                    }
                }

                _startMethod.Invoke(_rc, null);
                _started = true;
                _wasPlaying = true; // NewStartPlayback sets playBack = true synchronously
                GOIRLPlugin.Log.LogInfo("AUTOPLAY_STARTED: NewStartPlayback() invoked (headless-capable, no key/focus)");
            }
            catch (Exception e)
            {
                GOIRLPlugin.Log.LogError("AUTOPLAY: start failed: " + e);
                _enabled = false;
            }
        }

        // playBack drops to false when the timeline ends; log a marker on that edge for the capture script
        private static void WatchForCompletion()
        {
            if (_doneLogged || _playBackField == null || _rc == null) return;
            bool playing;
            try { playing = (bool)_playBackField.GetValue(_rc); }
            catch { return; }

            if (_wasPlaying && !playing)
            {
                _doneLogged = true;
                GOIRLPlugin.Log.LogInfo("PLAYBACK_DONE: playback finished (playBack -> false)");
            }
            _wasPlaying = playing;
        }

        private static Type FindRewindControllerType()
        {
            // the type sits in the global namespace of the record build, so scan every loaded assembly
            try
            {
                foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                {
                    var t = asm.GetType("RewindController", false);
                    if (t != null) return t;
                }
            }
            catch { }
            return null;
        }
    }
}
