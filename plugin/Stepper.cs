using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace Goi
{
    // Blocks the main thread at the start of every physics step until the client sends the next command.
    // Protocol, little-endian over TCP, one client:
    //   plugin hello: "GOI0", i32 version, i32 captureFramerate, f32 fixedDeltaTime, u8 trackpad, f32 sensitivity,
    //                 i32 body count, then per body i32 length + UTF-8 path
    //   'S' f32 dx f32 dy  run one step with this mouse delta; the state comes back at the next step's start
    //   'G'                send the state now
    //   'V'                send i32 length + snapshot
    //   'L' i32 length + snapshot   restore it, then send the state
    //   state: i32 Time.frameCount, f32 Time.time at the last Update, f32 Time.fixedTime, then per body 6 f32:
    //          position x y, rotation, velocity x y, angular velocity
    [DefaultExecutionOrder(-32000)]
    sealed class Stepper : MonoBehaviour
    {
        const int VERSION = 0;
        internal static float Dx;
        internal static float Dy;

        TcpListener listener;
        ManualLogSource log;
        BinaryReader rd;
        BinaryWriter wr;
        PlayerControl pc;
        Rigidbody2D[] bodies;
        FieldInfo[] pcFields;
        FieldInfo[] hammerFields;
        HammerCollisions hammer;
        bool replyPending;
        bool continued;
        float updateTime;

        internal void Listen(int port, ManualLogSource logger)
        {
            log = logger;
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            log.LogInfo("lockstep listening on 127.0.0.1:" + port);
        }

        // inside FixedUpdate Time.time reads as fixedTime; the clock Update scripts such as CraneMove see is this one
        void Update()
        {
            updateTime = Time.time;
            if (pc == null && !continued)
            {
                Continue();
            }
        }

        // presses Continue on the title menu once it accepts clicks; LoadNewestSave is patched, so this starts a new game
        void Continue()
        {
            var loader = FindObjectOfType<Loader>();
            if (loader == null || !Traverse.Create(loader).Field<bool>("safeToClick").Value ||
                !Traverse.Create(loader).Field<bool>("loadFinished").Value)
            {
                return;
            }
            log.LogInfo("lockstep pressing Continue at frame " + Time.frameCount);
            loader.ContinueGame();
            continued = true;
        }

        void FixedUpdate()
        {
            if (pc == null && !Begin())
            {
                return;
            }
            pc.trackpad = Plugin.Trackpad;
            if (replyPending)
            {
                WriteState();
                replyPending = false;
            }
            try
            {
                Serve();
            }
            catch (IOException e)
            {
                // a lockstep game with no client must not run on by itself
                log.LogError("lockstep connection lost (" + e.Message + "); quitting");
                Application.Quit();
                enabled = false;
            }
        }

        void Serve()
        {
            while (true)
            {
                byte op = rd.ReadByte();
                switch (op)
                {
                case (byte)'S':
                    Dx = rd.ReadSingle();
                    Dy = rd.ReadSingle();
                    replyPending = true;
                    return;
                case (byte)'G':
                    WriteState();
                    break;
                case (byte)'V':
                    byte[] blob = Save();
                    wr.Write(blob.Length);
                    wr.Write(blob);
                    wr.Flush();
                    break;
                case (byte)'L':
                    Load(rd.ReadBytes(rd.ReadInt32()));
                    WriteState();
                    break;
                default:
                    throw new IOException("unknown lockstep op " + op);
                }
            }
        }

        // waits for the climber to exist, then for the client
        bool Begin()
        {
            pc = FindObjectOfType<PlayerControl>();
            if (pc == null)
            {
                return false;
            }
            hammer = pc.tip.GetComponent<HammerCollisions>();
            var list = new List<Rigidbody2D>();
            foreach (var rb in FindObjectsOfType<Rigidbody2D>())
            {
                if (rb.bodyType != RigidbodyType2D.Static)
                {
                    list.Add(rb);
                }
            }
            var paths = new Dictionary<Rigidbody2D, string>();
            foreach (var rb in list)
            {
                paths[rb] = PathOf(rb.transform);
            }
            list.Sort((a, b) => string.CompareOrdinal(paths[a], paths[b]));
            bodies = list.ToArray();
            pcFields = ValueFields(typeof(PlayerControl));
            hammerFields = ValueFields(typeof(HammerCollisions));

            log.LogInfo("lockstep waiting for a client, " + bodies.Length + " bodies");
            var client = listener.AcceptTcpClient();
            client.NoDelay = true;
            var stream = client.GetStream();
            rd = new BinaryReader(stream);
            wr = new BinaryWriter(stream);
            wr.Write(Encoding.ASCII.GetBytes("GOI0"));
            wr.Write(VERSION);
            wr.Write(Time.captureFramerate);
            wr.Write(Time.fixedDeltaTime);
            wr.Write((byte)(Plugin.Trackpad ? 1 : 0));
            wr.Write(Traverse.Create(pc).Field<float>("mouseSensitivity").Value);
            wr.Write(bodies.Length);
            foreach (var rb in bodies)
            {
                byte[] name = Encoding.UTF8.GetBytes(paths[rb]);
                wr.Write(name.Length);
                wr.Write(name);
            }
            wr.Flush();
            log.LogInfo("lockstep client connected at frame " + Time.frameCount);
            return true;
        }

        // sibling indices make the path unique when names repeat
        static string PathOf(Transform t)
        {
            var sb = new StringBuilder();
            for (; t != null; t = t.parent)
            {
                sb.Insert(0, "/" + t.name + "#" + t.GetSiblingIndex());
            }
            return sb.ToString();
        }

        void WriteState()
        {
            wr.Write(Time.frameCount);
            wr.Write(updateTime);
            wr.Write(Time.fixedTime);
            foreach (var rb in bodies)
            {
                Vector2 p = rb.position;
                Vector2 v = rb.velocity;
                wr.Write(p.x);
                wr.Write(p.y);
                wr.Write(rb.rotation);
                wr.Write(v.x);
                wr.Write(v.y);
                wr.Write(rb.angularVelocity);
            }
            wr.Flush();
        }

        // shortcut: bodies plus the value fields of PlayerControl and HammerCollisions only; the save and load probes decide what else a full snapshot needs
        byte[] Save()
        {
            var ms = new MemoryStream();
            var w = new BinaryWriter(ms);
            foreach (var rb in bodies)
            {
                w.Write(rb.position.x);
                w.Write(rb.position.y);
                w.Write(rb.rotation);
                w.Write(rb.velocity.x);
                w.Write(rb.velocity.y);
                w.Write(rb.angularVelocity);
            }
            WriteFields(w, pc, pcFields);
            WriteFields(w, hammer, hammerFields);
            return ms.ToArray();
        }

        void Load(byte[] blob)
        {
            var r = new BinaryReader(new MemoryStream(blob));
            try
            {
                foreach (var rb in bodies)
                {
                    rb.position = new Vector2(r.ReadSingle(), r.ReadSingle());
                    rb.rotation = r.ReadSingle();
                    rb.velocity = new Vector2(r.ReadSingle(), r.ReadSingle());
                    rb.angularVelocity = r.ReadSingle();
                }
                ReadFields(r, pc, pcFields);
                ReadFields(r, hammer, hammerFields);
            }
            catch (EndOfStreamException)
            {
                throw new IOException("snapshot too short for this plugin build");
            }
            if (r.BaseStream.Position != blob.Length)
            {
                throw new IOException("snapshot has " + (blob.Length - r.BaseStream.Position) + " extra bytes");
            }
        }

        static FieldInfo[] ValueFields(Type type)
        {
            var list = new List<FieldInfo>();
            foreach (var f in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
            {
                Type t = f.FieldType;
                if (t == typeof(float) || t == typeof(int) || t == typeof(bool) || t == typeof(Vector2) ||
                    t == typeof(Vector3))
                {
                    list.Add(f);
                }
            }
            list.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
            return list.ToArray();
        }

        static void WriteFields(BinaryWriter w, object target, FieldInfo[] fields)
        {
            foreach (var f in fields)
            {
                object v = f.GetValue(target);
                if (v is float fv)
                {
                    w.Write(fv);
                }
                else if (v is int iv)
                {
                    w.Write(iv);
                }
                else if (v is bool bv)
                {
                    w.Write(bv);
                }
                else if (v is Vector2 v2)
                {
                    w.Write(v2.x);
                    w.Write(v2.y);
                }
                else
                {
                    var v3 = (Vector3)v;
                    w.Write(v3.x);
                    w.Write(v3.y);
                    w.Write(v3.z);
                }
            }
        }

        static void ReadFields(BinaryReader r, object target, FieldInfo[] fields)
        {
            foreach (var f in fields)
            {
                Type t = f.FieldType;
                if (t == typeof(float))
                {
                    f.SetValue(target, r.ReadSingle());
                }
                else if (t == typeof(int))
                {
                    f.SetValue(target, r.ReadInt32());
                }
                else if (t == typeof(bool))
                {
                    f.SetValue(target, r.ReadBoolean());
                }
                else if (t == typeof(Vector2))
                {
                    f.SetValue(target, new Vector2(r.ReadSingle(), r.ReadSingle()));
                }
                else
                {
                    f.SetValue(target, new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle()));
                }
            }
        }
    }
}
