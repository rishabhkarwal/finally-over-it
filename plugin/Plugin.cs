using BepInEx;
using BepInEx.Configuration;
using HarmonyLib;
using Rewired;
using UnityEngine;

namespace Goi
{
    [BepInPlugin("goi.lockstep", "Goi", "0.1.0")]
    public sealed class Plugin : BaseUnityPlugin
    {
        // set once in Awake; with no port the plugin patches nothing and the game plays as normal
        internal static bool Trackpad;
        internal static float Sensitivity;

        void Awake()
        {
            int port = Config.Bind("lockstep", "port", 0, "TCP port on 127.0.0.1; 0 leaves the game untouched").Value;
            Trackpad = Config.Bind("lockstep", "trackpad", false, "value forced into PlayerControl.trackpad").Value;
            Sensitivity = Config.Bind("lockstep", "sensitivity", 1f, "value forced into PlayerControl.SetSensitivity").Value;
            int maxFps = Config.Bind("lockstep", "max_fps", -1, "wall-clock frame cap so a run can share the machine; -1 is uncapped").Value;
            if (port == 0)
            {
                Logger.LogInfo("no port set; lockstep off");
                return;
            }
            // one frame per physics step on game time, whatever the wall clock does
            Time.captureFramerate = 120;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = maxFps;
            Application.runInBackground = true;
            new Harmony("goi.lockstep").PatchAll(typeof(Plugin).Assembly);
            var host = new GameObject("GoiStepper");
            DontDestroyOnLoad(host);
            host.AddComponent<Stepper>().Listen(port, Logger);
        }
    }

    [HarmonyPatch(typeof(Player), nameof(Player.GetAxis), typeof(string))]
    static class GetAxisPatch
    {
        static bool Prefix(string __0, ref float __result)
        {
            switch (__0)
            {
            case "mouseX":
                __result = Stepper.Dx;
                return false;
            case "mouseY":
                __result = Stepper.Dy;
                return false;
            case "StickLX":
            case "StickLY":
            case "StickRX":
            case "StickRY":
                __result = 0f;
                return false;
            default:
                return true;
            }
        }
    }

    // the settings menu would apply the user's own MouseSensitivity pref
    [HarmonyPatch(typeof(PlayerControl), nameof(PlayerControl.SetSensitivity))]
    static class SetSensitivityPatch
    {
        static void Prefix(ref float __0) => __0 = Plugin.Sensitivity;
    }

    // New Game deletes the user's saves from the shared PlayerPrefs; the stepper uses Continue instead
    [HarmonyPatch(typeof(Loader), nameof(Loader.StartGame))]
    static class StartGamePatch
    {
        static bool Prefix() => false;
    }

    // the game's PlayerPrefs domain is shared with the user's own save: never read or write it
    [HarmonyPatch(typeof(Saviour), nameof(Saviour.SaveGameNow))]
    static class SaveGameNowPatch
    {
        static bool Prefix() => false;
    }

    // would resize the window to the user's saved resolution and can write it back to the shared PlayerPrefs
    [HarmonyPatch(typeof(SettingsManager), "LoadResolution")]
    static class LoadResolutionPatch
    {
        static bool Prefix() => false;
    }

    [HarmonyPatch(typeof(Saviour), nameof(Saviour.LoadNewestSave))]
    static class LoadNewestSavePatch
    {
        static bool Prefix(ref bool __result)
        {
            __result = false;
            return false;
        }
    }
}
