using System;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using BepInEx;
using HarmonyLib;
using UnityEngine;

namespace GOIRLPlugin
{
    [BepInPlugin(PluginGuid, PluginName, PluginVersion)]
    public sealed class GOIRLPlugin : BaseUnityPlugin
    {
        public const string PluginGuid    = "com.rish.goirlplugin";
        public const string PluginName    = "GOI RL Plugin";
        public const string PluginVersion = "0.1.0";

        // written by Unity thread, read by server thread
        public static ObsData       LatestObs      = new ObsData();
        public static volatile bool ObsReady       = false;

        // written by server thread, read by Unity thread
        public static float         ActionDX        = 0f;
        public static float         ActionDY        = 0f;
        public static volatile bool ActionReady     = false;
        public static volatile bool ResetRequested  = false;
        public static volatile bool StartRequested  = false;
        public static volatile bool ClientConnected  = false;
        public static volatile bool Passthrough      = false;  // log-only mode: real mouse drives the game

        // keep the real mouse off training windows; BepInEx/human.txt turns this off for harness.py recordings
        public static volatile bool MouseLockout = true;

        // set by PatchPlayerControlStart once the gameplay scene is loaded
        public static volatile bool InGame = false;

        // Time.time at episode start, for the splits HUD
        public static float EpisodeStartTime = 0f;

        public static BepInEx.Logging.ManualLogSource Log;

        private Harmony _harmony;
        private Thread  _serverThread;

        private int _resolutionTick = 0;
        private int _audioTick = 0;

        private bool _qualityDone   = false;
        private int  _qualityFrames = 0;

        private void ApplyLowQuality()
        {
            // deferred: touching QualitySettings in Awake crashed the player and left a dialog that blocked later launches
            if (_qualityDone || _qualityFrames++ < 600) return;
            _qualityDone = true;
            try
            {
                QualitySettings.masterTextureLimit   = LOW_TEXTURE_LEVEL;
                QualitySettings.shadows              = ShadowQuality.Disable;
                QualitySettings.shadowDistance       = 0f;
                QualitySettings.antiAliasing         = 0;
                QualitySettings.anisotropicFiltering = AnisotropicFiltering.Disable;
                QualitySettings.realtimeReflectionProbes = false;
                QualitySettings.softParticles        = false;
                QualitySettings.lodBias              = 0.3f;
                QualitySettings.pixelLightCount      = 0;
                Resources.UnloadUnusedAssets();
                Log.LogInfo("render quality reduced for training");
            }
            catch (Exception e) { Log.LogWarning("quality: " + e.Message); }
        }

        private int  _camTick   = 0;
        private bool _camWanted  = true;

        private void UpdateCameraGating()
        {
            // sensing is raycasts, so turn the cameras off while training; the ray overlay turns them back on
            if ((_camTick++ % 120) != 0) return;
            bool watching;
            try
            {
                watching = System.IO.File.Exists(
                    System.IO.Path.Combine(Paths.BepInExRootPath, "show_rays.txt"));
            }
            catch { watching = true; }

            if (watching == _camWanted) return;
            _camWanted = watching;
            try
            {
                foreach (var cam in Camera.allCameras)
                    if (cam != null) cam.enabled = watching;
                Log.LogInfo("camera rendering " + (watching ? "on" : "off"));
            }
            catch (Exception e) { Log.LogWarning("camera gate: " + e.Message); }
        }

        private void Update()
        {
            // unattended TAS playback when autoplay.txt exists (see AutoPlay.cs)
            AutoPlay.Tick();

            // world dump when BepInEx/dump_world.txt exists (see WorldDump.cs)
            WorldDump.Tick();

            // leave a human's window and camera alone: playable size, still rendering
            if (MouseLockout)
            {
                ApplyLowQuality();
                UpdateCameraGating();
            }

            // Unity 2017 on macOS can restore the window size, so keep nudging it back
            if (!MouseLockout)
            {
                // human recording: nothing to enforce, keep audio for feedback
            }
            else if ((_resolutionTick++ % 30) == 0)
            {
                Screen.SetResolution(640, 400, false);
                SilenceAudio();
            }
            else if ((_audioTick++ % 120) == 0)
            {
                SilenceAudio();
            }
        }

        private void OnGUI()
        {
            // the splits overlay gates itself on BepInEx/show_rays.txt
            SplitsHud.Draw();
        }

        private void Awake()
        {
            Log = Logger;
            Log.LogInfo("GOI RL Plugin initialising");

            // harness.py records human play, so that instance keeps its mouse
            try
            {
                MouseLockout = !System.IO.File.Exists(
                    System.IO.Path.Combine(Paths.BepInExRootPath, "human.txt"));
            }
            catch { }
            Log.LogInfo("mouse lockout: " + (MouseLockout ? "on" : "off (human.txt present)"));

            Application.runInBackground = true;

            // cap rendering: an uncapped hidden instance used ~283% CPU and starved physics
            QualitySettings.vSyncCount  = 0;   // vSync would override targetFrameRate
            Application.targetFrameRate = TARGET_FRAME_RATE;
            // a human needs a playable window; training wants the small one
            if (MouseLockout)
                Screen.SetResolution(640, 400, false);
            else
                Screen.SetResolution(1280, 800, false);
            if (MouseLockout)
                SilenceAudio();  // silence Unity audio for training instances
            _harmony = new Harmony(PluginGuid);
            _harmony.PatchAll(typeof(GOIRLPlugin).Assembly);
            _serverThread = new Thread(ServerLoop) { IsBackground = true, Name = "GOIRLPlugin-Server" };
            _serverThread.Start();
        }

        private static void SilenceAudio()
        {
            // volume 0 can leave AudioSources playing, so stop them as scenes load
            AudioListener.volume = 0f;
            AudioListener.pause = true;

            foreach (var listener in UnityEngine.Object.FindObjectsOfType<AudioListener>())
                listener.enabled = false;

            foreach (var source in UnityEngine.Object.FindObjectsOfType<AudioSource>())
            {
                source.Stop();
                source.mute = true;
                source.volume = 0f;
                source.enabled = false;
            }
        }

        private void OnDestroy()
        {
            _harmony?.UnpatchSelf();
            _serverThread = null;
        }

        private static int ReadPort()
        {
            // each instance reads its port from BepInEx/port.txt (default 9999)
            try
            {
                string path = System.IO.Path.Combine(Paths.BepInExRootPath, "port.txt");
                if (System.IO.File.Exists(path))
                    return int.Parse(System.IO.File.ReadAllText(path).Trim());
            }
            catch { }
            return 9999;
        }

        // long enough for a slow PPO update, short enough to free the port before a relaunch
        private const int CLIENT_READ_TIMEOUT_MS = 300000;

        // well above the physics rate so it never holds up FixedUpdate
        private const int TARGET_FRAME_RATE = 60;

        // mip level 2 is quarter resolution: invisible to raycasts, but a large share of memory
        private const int LOW_TEXTURE_LEVEL = 2;

        private static void ServerLoop()
        {
            int port = ReadPort();
            TcpListener listener = null;

            // any exception in accept used to kill this thread and the port with it, so rebuild the listener instead
            while (true)
            {
                try
                {
                    if (listener == null)
                    {
                        listener = new TcpListener(IPAddress.Loopback, port);
                        listener.Start();
                        Log.LogInfo($"Listening on 127.0.0.1:{port}");
                    }

                    TcpClient client = listener.AcceptTcpClient();
                    // time the read out, or a trainer that died uncleanly parks HandleClient in ReadLine for good
                    client.ReceiveTimeout = CLIENT_READ_TIMEOUT_MS;
                    try   { HandleClient(client); }
                    catch (Exception e) { Debug.LogError("[GOIRLPlugin] client error: " + e.Message); }
                    finally
                    {
                        try { client.Close(); } catch { }
                        ClientConnected = false;
                        Passthrough     = false;
                        ActionReady     = true;   // never leave FixedUpdate blocked
                    }
                }
                catch (Exception e)
                {
                    // rebuild the listener; losing the port leaves an invisible instance holding a core and 750 MB
                    Log.LogWarning("[GOIRLPlugin] accept failed, rebuilding listener: " + e.Message);
                    try { if (listener != null) listener.Stop(); } catch { }
                    listener = null;
                    ClientConnected = false;
                    ActionReady     = true;
                    Thread.Sleep(1000);
                }
            }
        }

        private static void HandleClient(TcpClient client)
        {
            var reader = new StreamReader(client.GetStream(), Encoding.UTF8);
            var writer = new StreamWriter(client.GetStream(), Encoding.UTF8) { AutoFlush = true };

            ClientConnected = true;

            // wait for "start", call Loader.StartGame and wait for PlayerControl.Start; skip if already in game
            if (!InGame)
            {
                // wait for the trainer's {"cmd":"start"}
                string startLine = reader.ReadLine();
                if (startLine == null) { ClientConnected = false; return; }

                if (startLine.IndexOf("\"start\"", StringComparison.Ordinal) >= 0)
                {
                    StartRequested = true;

                    // wait up to 90 s for InGame (set by PatchPlayerControlStart)
                    var deadline = DateTime.UtcNow.AddSeconds(90);
                    while (!InGame && DateTime.UtcNow < deadline)
                        Thread.Sleep(50);
                }

                if (!InGame)
                {
                    writer.WriteLine("{\"status\":\"start_timeout\"}");
                    ClientConnected = false;
                    return;
                }

                writer.WriteLine("{\"status\":\"in_game\"}");
            }

            // RL obs and action loop
            while (client.Connected)
            {
                while (!ObsReady)
                    Thread.Sleep(1);
                ObsReady = false;

                writer.WriteLine(Serialise(LatestObs));

                string line = reader.ReadLine();
                if (line == null) break;
                ParseCommand(line);
            }
            ClientConnected = false;
            Passthrough = false;
            ActionReady = true;
        }

        public static float SpawnPX      = -44.292595f;
        public static float SpawnPY      = -2.4218144f;
        public static float SpawnAngle   = 0f;
        public static float SpawnAngVel  = 0f;
        public static float SpawnExt     = -0.352f;
        public static float SpawnExtVel  = 0f;
        public static bool  SpawnOverride = false;

        private static void ParseCommand(string json)
        {
            if (json.IndexOf("\"reset\"", StringComparison.Ordinal) >= 0)
            {
                // optional full spawn: {"cmd":"reset","px":...,"py":...,"angle":...,"angvel":...,"ext":...,"ext_vel":...}
                if (json.IndexOf("\"px\"", StringComparison.Ordinal) >= 0)
                {
                    SpawnPX      = ParseFloat(json, "px");
                    SpawnPY      = ParseFloat(json, "py");
                    SpawnAngle   = ParseFloat(json, "angle");
                    SpawnAngVel  = ParseFloat(json, "angvel");
                    SpawnExt     = ParseFloat(json, "ext");
                    SpawnExtVel  = ParseFloat(json, "ext_vel");
                    SpawnOverride = true;
                }
                else
                {
                    SpawnOverride = false;
                }
                ResetRequested = true;
                Passthrough    = false;
                ActionDX       = 0f;
                ActionDY       = 0f;
                ActionReady    = true;
            }
            else if (json.IndexOf("\"passthrough\"", StringComparison.Ordinal) >= 0)
            {
                Passthrough = true;
                ActionReady = true;  // unblock FixedUpdate so obs keeps flowing
            }
            else
            {
                Passthrough = false;
                ActionDX    = ParseFloat(json, "mouse_dx");
                ActionDY    = ParseFloat(json, "mouse_dy");
                ActionReady = true;
            }
        }

        private static string F(float value) =>
            value.ToString("F4", CultureInfo.InvariantCulture);

        private static string Serialise(ObsData o) =>
            "{" +
            "\"px\":"             + F(o.px)             + "," +
            "\"py\":"             + F(o.py)             + "," +
            "\"vx\":"             + F(o.vx)             + "," +
            "\"vy\":"             + F(o.vy)             + "," +
            "\"tip_x\":"          + F(o.tip_x)          + "," +
            "\"tip_y\":"          + F(o.tip_y)          + "," +
            "\"hammer_angle\":"   + F(o.hammer_angle)   + "," +
            "\"hammer_angvel\":"  + F(o.hammer_angvel)  + "," +
            "\"hammer_ext\":"     + F(o.hammer_ext)     + "," +
            "\"hammer_ext_vel\":" + F(o.hammer_ext_vel) + "," +
            "\"game_time\":"      + F(o.game_time)      + "," +
            "\"max_height\":"     + F(o.max_height)     + "," +
            "\"done\":"           + (o.done ? "true" : "false")    + "," +
            "\"hammer_stuck\":"   + (o.hammer_stuck ? "true" : "false") + "," +
            "\"wedge_depth\":"    + F(o.wedge_depth) + "," +
            "\"terrain\":"        + PatchPlayerControlFixedUpdate.TerrainJson() + "," +
            "\"terrain_heading\":" + F(PatchPlayerControlFixedUpdate.TerrainHeading) + "," +
            PatchPlayerControlFixedUpdate.ExtraSensorJson() +
            "}";

        private static float ParseFloat(string json, string key)
        {
            int i = json.IndexOf("\"" + key + "\"", StringComparison.Ordinal);
            if (i < 0) return 0f;
            i = json.IndexOf(':', i) + 1;
            int end = json.IndexOfAny(new[] { ',', '}' }, i);
            return float.Parse(json.Substring(i, end - i).Trim(),
                               CultureInfo.InvariantCulture);
        }
    }

    public class ObsData
    {
        public float px, py;
        public float vx, vy;
        public float tip_x, tip_y;
        public float hammer_angle, hammer_angvel;
        public float hammer_ext,   hammer_ext_vel;
        public float game_time,    max_height;
        public bool  done;
        public bool  hammer_stuck;
        public float wedge_depth;
    }
}
