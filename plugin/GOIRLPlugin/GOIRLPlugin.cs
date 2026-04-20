using System;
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
        public static volatile bool ClientConnected = false;

        // set by PatchPlayerControlStart once the gameplay scene is loaded
        public static volatile bool InGame = false;

        public static BepInEx.Logging.ManualLogSource Log;

        private Harmony _harmony;
        private Thread  _serverThread;

        private int _resolutionFrames = 60;  // enforce the resolution for the first 60 frames

        private void Update()
        {
            if (_resolutionFrames > 0)
            {
                Screen.SetResolution(640, 400, false);
                AudioListener.volume = 0f;
                _resolutionFrames--;
            }
        }

        private void Awake()
        {
            Log = Logger;
            Log.LogInfo("GOI RL Plugin initialising");
            Application.runInBackground = true;
            Screen.SetResolution(640, 400, false);
            AudioListener.volume = 0f;  // silence all Unity audio for this instance
            _harmony = new Harmony(PluginGuid);
            _harmony.PatchAll(typeof(GOIRLPlugin).Assembly);
            _serverThread = new Thread(ServerLoop) { IsBackground = true, Name = "GOIRLPlugin-Server" };
            _serverThread.Start();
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

        private static void ServerLoop()
        {
            int port = ReadPort();
            Log.LogInfo($"Listening on 127.0.0.1:{port}");
            var listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();

            while (true)
            {
                TcpClient client = listener.AcceptTcpClient();
                try   { HandleClient(client); }
                catch (Exception e) { Debug.LogError("[GOIRLPlugin] client error: " + e.Message); }
                finally { client.Close(); }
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
        }

        private static void ParseCommand(string json)
        {
            if (json.IndexOf("\"reset\"", StringComparison.Ordinal) >= 0)
            {
                ResetRequested = true;
                ActionDX       = 0f;
                ActionDY       = 0f;
                ActionReady    = true;
            }
            else
            {
                ActionDX    = ParseFloat(json, "mouse_dx");
                ActionDY    = ParseFloat(json, "mouse_dy");
                ActionReady = true;
            }
        }

        private static string Serialise(ObsData o) =>
            "{" +
            "\"px\":"             + o.px.ToString("F4")            + "," +
            "\"py\":"             + o.py.ToString("F4")            + "," +
            "\"vx\":"             + o.vx.ToString("F4")            + "," +
            "\"vy\":"             + o.vy.ToString("F4")            + "," +
            "\"hammer_angle\":"   + o.hammer_angle.ToString("F4")  + "," +
            "\"hammer_angvel\":"  + o.hammer_angvel.ToString("F4") + "," +
            "\"hammer_ext\":"     + o.hammer_ext.ToString("F4")    + "," +
            "\"hammer_ext_vel\":" + o.hammer_ext_vel.ToString("F4")+ "," +
            "\"game_time\":"      + o.game_time.ToString("F4")     + "," +
            "\"max_height\":"     + o.max_height.ToString("F4")    + "," +
            "\"done\":"           + (o.done ? "true" : "false")    +
            "}";

        private static float ParseFloat(string json, string key)
        {
            int i = json.IndexOf("\"" + key + "\"", StringComparison.Ordinal);
            if (i < 0) return 0f;
            i = json.IndexOf(':', i) + 1;
            int end = json.IndexOfAny(new[] { ',', '}' }, i);
            return float.Parse(json.Substring(i, end - i).Trim(),
                               System.Globalization.CultureInfo.InvariantCulture);
        }
    }

    public class ObsData
    {
        public float px, py;
        public float vx, vy;
        public float hammer_angle, hammer_angvel;
        public float hammer_ext,   hammer_ext_vel;
        public float game_time,    max_height;
        public bool  done;
    }
}