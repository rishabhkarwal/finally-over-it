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

        // written by the Unity main thread, read by the server thread
        public static ObsData        LatestObs        = new ObsData();
        public static volatile bool  ObsReady         = false;

        // written by the server thread, read by the Unity main thread
        public static float          ActionDX         = 0f;
        public static float          ActionDY         = 0f;
        public static volatile bool  ActionReady      = false;
        public static volatile bool  ResetRequested   = false;

        // set by the server thread, applied on the main thread, since the Unity API is main-thread only

        private Harmony _harmony;
        private Thread  _serverThread;

        private void Awake()
        {
            Logger.LogInfo("GOI RL Plugin initialising");
            _harmony = new Harmony(PluginGuid);
            _harmony.PatchAll(typeof(GOIRLPlugin).Assembly);

            _serverThread = new Thread(ServerLoop) { IsBackground = true, Name = "GOIRLPlugin-Server" };
            _serverThread.Start();
            Logger.LogInfo("Listening on 127.0.0.1:9999");
        }

        private void OnDestroy()
        {
            _harmony?.UnpatchSelf();
            _serverThread = null;
        }

        private static void ServerLoop()
        {
            var listener = new TcpListener(IPAddress.Loopback, 9999);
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

            while (client.Connected)
            {
                // wait for the main thread to write an observation
                int waited = 0;
                while (!ObsReady)
                {
                    Thread.Sleep(1);
                    if (++waited > 5000) throw new TimeoutException("no obs from game");
                }
                ObsReady = false;

                writer.WriteLine(Serialise(LatestObs));

                string line = reader.ReadLine();
                if (line == null) break;
                ParseCommand(line);
            }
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
            "\"px\":"            + o.px.ToString("F4")           + "," +
            "\"py\":"            + o.py.ToString("F4")           + "," +
            "\"vx\":"            + o.vx.ToString("F4")           + "," +
            "\"vy\":"            + o.vy.ToString("F4")           + "," +
            "\"hammer_angle\":"  + o.hammer_angle.ToString("F4") + "," +
            "\"hammer_angvel\":" + o.hammer_angvel.ToString("F4")+ "," +
            "\"hammer_ext\":"    + o.hammer_ext.ToString("F4")   + "," +
            "\"hammer_ext_vel\":"+ o.hammer_ext_vel.ToString("F4")+"," +
            "\"game_time\":"     + o.game_time.ToString("F4")    + "," +
            "\"max_height\":"    + o.max_height.ToString("F4")   + "," +
            "\"done\":"          + (o.done ? "true" : "false")   +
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