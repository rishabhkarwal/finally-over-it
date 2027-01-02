using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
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
    //   'H'                send u64 address of the main executable's Mach-O header (slide = it - 0x100000000)
    //   'R' u64 addr i32 n send n bytes read from addr
    //   'W' u64 addr i32 n + n bytes   write them to addr
    //   'M' i32 n          send u64 address of n new zeroed bytes, never freed
    //   'C' u64 fn, 6 u64 integer args, 4 f32 float args, u8 float result   call fn under SysV;
    //                 send u64 rax and f32 xmm0, the one not asked for as 0
    //   'P'                send u64 native pointers of PlayerControl's mouseCurve, trackpadCurve, stickCurve
    //   'T' u8 on          on: start a new FrameLog; off: stop it, send i32 length + log, i32 length + side stream
    //   'X'                per body: i64 native Rigidbody2D pointer, then the Transform's local position xyz,
    //                      rotation xyzw and scale xyz as 10 f32 now, then the same 10 f32 as they were straight
    //                      after the last physics step's write-back, then that moment's b2Body flags, xf.p x y
    //                      and sweep.a as 4 raw u32 (all 0 before the first step)
    //   'Q'                i32 n, then per CraneMove: i64 native Rigidbody2D pointer, f32 initialPos x y
    //   'K'                PotSounds then HammerCollisions contact state (WriteContactScripts), then i32 Terrain layer
    //   'A'                send what an agent needs beyond the state, from PlayerControl: 9 f32 mouseSnap, inputsToSkip,
    //                      pauseInputTimer, mouseVelocityAverage, oldAngle, mouseInput xy, mw xy
    //   'N'                the hand animation that sets the Hub's z, as the last LateUpdate left it (WritePose)
    //   'O' f32 angle f32 extension f32 dt   set the Animator's two parameters, update it by dt, then as 'N'; no hand IK has run yet
    //   'B' i32 length + UTF-8 table   show the splits against this table (Hud)
    //   'Z' two of i32 length + UTF-8 path   show the first recording, if named, and record this run to the second (Ghost)
    //   state: i32 Time.frameCount, f32 Time.time at the last Update, f32 Time.fixedTime, then per body 6 f32:
    //          position x y, rotation, velocity x y, angular velocity
    [DefaultExecutionOrder(-32000)]
    sealed class Stepper : MonoBehaviour
    {
        const int VERSION = 1;
        internal static float Dx;
        internal static float Dy;

        TcpListener listener;
        ManualLogSource log;
        BinaryReader rd;
        BinaryWriter wr;
        PlayerControl pc;
        Rigidbody2D pot;
        Hud hud;
        Narrator narrator;
        PoseControl pose;
        Rigidbody2D[] bodies;
        FieldInfo[] pcFields;
        FieldInfo[] hammerFields;
        HammerCollisions hammer;
        bool replyPending;
        bool continued;
        int continuedAt;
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
            else if (pc == null && Time.frameCount >= continuedAt + 21)
            {
                HoldClock();
            }
        }

        // the level loads 22 frames after Continue, so a fixed frame gives the crane the same clock on every launch
        const int CONTINUE_AT = 1500;

        // presses Continue on the title menu once it accepts clicks; LoadNewestSave is patched, so this starts a new game
        void Continue()
        {
            var loader = FindObjectOfType<Loader>();
            var load = loader == null ? null : Traverse.Create(loader).Field<AsyncOperation>("async").Value;
            if (load != null && load.progress < 0.9f)
            {
                // the menu accepts clicks at 81% loaded; slow frames let the load finish before CONTINUE_AT
                System.Threading.Thread.Sleep(50);
                return;
            }
            if (loader != null)
            {
                // a copy never played before asks which pointer you use and waits for a click
                loader.mouseQuery.SetActive(false);
            }
            if (Time.frameCount < CONTINUE_AT || loader == null || !Traverse.Create(loader).Field<bool>("safeToClick").Value ||
                !Traverse.Create(loader).Field<bool>("loadFinished").Value)
            {
                return;
            }
            log.LogInfo("lockstep pressing Continue at frame " + Time.frameCount);
            loader.ContinueGame();
            continued = true;
            continuedAt = Time.frameCount;
        }

#if OFFSETS
        delegate IntPtr NativeGet();
        IntPtr time;
        long gameTime;
        long fixedTime;
#endif

        // a busy machine opens the level many frames late; each of them starts from the same clock until it does
        void HoldClock()
        {
#if OFFSETS
            if (time == IntPtr.Zero)
            {
                var get = (IntPtr)(Offsets.TimeManager - 0x100000000 + _dyld_get_image_header(0).ToInt64());
                time = ((NativeGet)Marshal.GetDelegateForFunctionPointer(get, typeof(NativeGet)))();
                gameTime = Marshal.ReadInt64(time, Offsets.TimeGame);
                fixedTime = Marshal.ReadInt64(time, Offsets.TimeFixed);
                return;
            }
            Marshal.WriteInt64(time, Offsets.TimeGame, gameTime);
            Marshal.WriteInt64(time, Offsets.TimeFixed, fixedTime);
            System.Threading.Thread.Sleep(20);
#endif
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
                hud.Step(pot.position, narrator.timePlayedThisGame);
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
                    if (FrameLog.Side != null)
                    {
                        FrameLog.Side.Write((byte)'F');
                    }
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
                case (byte)'H':
                    wr.Write(_dyld_get_image_header(0).ToInt64());
                    wr.Flush();
                    break;
                case (byte)'R':
                    var at = new IntPtr(rd.ReadInt64());
                    var buf = new byte[rd.ReadInt32()];
                    Marshal.Copy(at, buf, 0, buf.Length);
                    wr.Write(buf);
                    wr.Flush();
                    break;
                case (byte)'W':
                    var to = new IntPtr(rd.ReadInt64());
                    byte[] data = rd.ReadBytes(rd.ReadInt32());
                    Marshal.Copy(data, 0, to, data.Length);
                    break;
                case (byte)'M':
                    int n = rd.ReadInt32();
                    IntPtr mem = Marshal.AllocHGlobal(n);
                    Marshal.Copy(new byte[n], 0, mem, n);
                    wr.Write(mem.ToInt64());
                    wr.Flush();
                    break;
                case (byte)'C':
                    Call();
                    break;
                case (byte)'F':
                    FloatProbe();
                    break;
                case (byte)'P':
                    var ptr = typeof(AnimationCurve).GetField("m_Ptr", BindingFlags.NonPublic | BindingFlags.Instance);
                    foreach (var curve in new[] { pc.mouseCurve, pc.trackpadCurve, pc.stickCurve })
                    {
                        wr.Write(((IntPtr)ptr.GetValue(curve)).ToInt64());
                    }
                    wr.Flush();
                    break;
                case (byte)'T':
                    if (rd.ReadByte() != 0)
                    {
                        FrameLog.Buffer = new MemoryStream();
                        FrameLog.W = new BinaryWriter(FrameLog.Buffer);
                        FrameLog.SideBuffer = new MemoryStream();
                        FrameLog.Side = new BinaryWriter(FrameLog.SideBuffer);
                        break;
                    }
                    byte[] frames = FrameLog.Buffer == null ? new byte[0] : FrameLog.Buffer.ToArray();
                    byte[] side = FrameLog.SideBuffer == null ? new byte[0] : FrameLog.SideBuffer.ToArray();
                    FrameLog.W = null;
                    FrameLog.Buffer = null;
                    FrameLog.Side = null;
                    FrameLog.SideBuffer = null;
                    wr.Write(frames.Length);
                    wr.Write(frames);
                    wr.Write(side.Length);
                    wr.Write(side);
                    wr.Flush();
                    break;
                case (byte)'X':
                    WriteLocals();
                    break;
                case (byte)'Q':
                    WriteCranes();
                    break;
                case (byte)'K':
                    WriteContactScripts();
                    break;
                case (byte)'A':
                    WriteControl();
                    break;
                case (byte)'N':
                    WritePose();
                    break;
                case (byte)'O':
                    pose.leftHand.localPosition = pose.rightHand.localPosition = new Vector3(0f, 0.522f, 0f);
                    pose.rightHandGripCenter.localPosition = new Vector3(0f, 0.171f, 0.063f);
                    pose.anim.SetFloat("Angle", rd.ReadSingle());
                    pose.anim.SetFloat("Extension", rd.ReadSingle());
                    pose.anim.Update(rd.ReadSingle());
                    WritePose();
                    break;
                case (byte)'B':
                    log.LogInfo("game time at the first move " + narrator.timePlayedThisGame.ToString("0.0000"));
                    hud.Begin(ReadText());
                    break;
                case (byte)'Z':
                    string show = ReadText();
                    gameObject.AddComponent<Ghost>().Begin(pc.transform.root, show, ReadText());
                    break;
                default:
                    throw new IOException("unknown lockstep op " + op);
                }
            }
        }

        string ReadText() => Encoding.UTF8.GetString(rd.ReadBytes(rd.ReadInt32()));

        float probeField;

        // float maths as this Mono JIT runs it, for porting game scripts: n (a, b, c) triples in, 11 results each out
        void FloatProbe()
        {
            int n = rd.ReadInt32();
            var v = new float[3 * n];
            for (int i = 0; i < v.Length; i++)
            {
                v[i] = rd.ReadSingle();
            }
            for (int i = 0; i < n; i++)
            {
                float a = v[3 * i], b = v[3 * i + 1], c = v[3 * i + 2];
                wr.Write((a + b) - a);
                wr.Write(a * b * c);
                wr.Write(Mathf.Sin(a));
                wr.Write(Mathf.Cos(a));
                wr.Write(Mathf.Atan2(a, b));
                wr.Write(Mathf.Pow(a, b));
                wr.Write(new Vector2(a, b).magnitude);
                wr.Write(Mathf.Sqrt(a));
                float t = a + b;
                wr.Write(t - a);
                probeField = a + b;
                wr.Write(probeField - a);
                var pv = new Vector2(a + b, c);
                wr.Write(pv.x - a);
            }
            wr.Flush();
        }

        // for tools/dump, which reads the macOS engine; nothing else calls it, so the plugin loads on every system
        [DllImport("/usr/lib/libSystem.dylib")]
        static extern IntPtr _dyld_get_image_header(uint index);

        // SysV assigns integer and float arguments to registers separately, so one signature reaches any function
        // with at most 6 integer or pointer and 4 float arguments
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate long NativeInt(long a, long b, long c, long d, long e, long f, float x, float y, float z, float w);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate float NativeFloat(long a, long b, long c, long d, long e, long f, float x, float y, float z, float w);

        void Call()
        {
            var fn = new IntPtr(rd.ReadInt64());
            var a = new long[6];
            for (int i = 0; i < 6; i++)
            {
                a[i] = rd.ReadInt64();
            }
            var x = new float[4];
            for (int i = 0; i < 4; i++)
            {
                x[i] = rd.ReadSingle();
            }
            var ri = (NativeInt)Marshal.GetDelegateForFunctionPointer(fn, typeof(NativeInt));
            var rf = (NativeFloat)Marshal.GetDelegateForFunctionPointer(fn, typeof(NativeFloat));
            bool wantFloat = rd.ReadByte() != 0;
            if (wantFloat)
            {
                wr.Write(0L);
                wr.Write(rf(a[0], a[1], a[2], a[3], a[4], a[5], x[0], x[1], x[2], x[3]));
            }
            else
            {
                wr.Write(ri(a[0], a[1], a[2], a[3], a[4], a[5], x[0], x[1], x[2], x[3]));
                wr.Write(0f);
            }
            wr.Flush();
        }

        // waits for the climber to exist, then for the client
        bool Begin()
        {
            pc = FindObjectOfType<PlayerControl>();
            if (pc == null)
            {
                return false;
            }
            pot = pc.GetComponent<Rigidbody2D>();
            hud = gameObject.AddComponent<Hud>();
            narrator = FindObjectOfType<Narrator>();
            pose = FindObjectOfType<PoseControl>();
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
            afterPhysics = new float[10 * bodies.Length];
            afterBodies = new int[4 * bodies.Length];
            StartCoroutine(RecordAfterPhysics());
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

        float[] afterPhysics;

        // WaitForFixedUpdate resumes after the physics write-back and before Update and LateUpdate scripts move transforms
        IEnumerator RecordAfterPhysics()
        {
            var wait = new WaitForFixedUpdate();
            while (true)
            {
                yield return wait;
                afterPhysics = Locals();
                afterBodies = RawBodies();
            }
        }

        int[] afterBodies;

        static readonly FieldInfo cachedPtr =
            typeof(UnityEngine.Object).GetField("m_CachedPtr", BindingFlags.NonPublic | BindingFlags.Instance);

        internal static long Native(UnityEngine.Object o)
        {
            return ((IntPtr)cachedPtr.GetValue(o)).ToInt64();
        }

        // the native b2Body behind each Rigidbody2D: flags, xf.p and sweep.a; zeros in a build without recs/Offsets.cs
        int[] RawBodies()
        {
            var v = new int[4 * bodies.Length];
#if OFFSETS
            for (int i = 0; i < bodies.Length; i++)
            {
                IntPtr b = Marshal.ReadIntPtr((IntPtr)cachedPtr.GetValue(bodies[i]), Offsets.RigidbodyBody);
                if (b == IntPtr.Zero)
                {
                    continue; // not simulated: no native body
                }
                v[4 * i] = Marshal.ReadInt32(b, Offsets.BodyFlags);
                v[4 * i + 1] = Marshal.ReadInt32(b, Offsets.BodyTransform);
                v[4 * i + 2] = Marshal.ReadInt32(b, Offsets.BodyTransformY);
                v[4 * i + 3] = Marshal.ReadInt32(b, Offsets.BodyAngle);
            }
#endif
            return v;
        }

        float[] Locals()
        {
            var v = new float[10 * bodies.Length];
            for (int i = 0; i < bodies.Length; i++)
            {
                Transform t = bodies[i].transform;
                Vector3 p = t.localPosition;
                Quaternion q = t.localRotation;
                Vector3 s = t.localScale;
                new[] { p.x, p.y, p.z, q.x, q.y, q.z, q.w, s.x, s.y, s.z }.CopyTo(v, 10 * i);
            }
            return v;
        }

        void WriteControl()
        {
            var control = Traverse.Create(pc);
            var mouse = control.Field<Vector2>("mouseInput").Value;
            var mw = control.Field<Vector2>("mw").Value;
            wr.Write(control.Field<bool>("mouseSnap").Value ? 1f : 0f);
            wr.Write((float)control.Field<int>("inputsToSkip").Value);
            wr.Write(control.Field<float>("pauseInputTimer").Value);
            wr.Write(control.Field<float>("mouseVelocityAverage").Value);
            wr.Write(control.Field<float>("oldAngle").Value);
            wr.Write(mouse.x);
            wr.Write(mouse.y);
            wr.Write(mw.x);
            wr.Write(mw.y);
            wr.Flush();
        }

        // 9 f32: Angle, Extension, the first layer's normalised time, hammerMeshHub's local euler z and world z, dudeMeshHub's world z,
        // center's world xy, Time.deltaTime; then i32 n and the bones from rightHandGripCenter up to the scene root,
        // each i32 length + name, then local position xyz, rotation xyzw and scale xyz
        void WritePose()
        {
            Animator anim = pose.anim;
            wr.Write(anim.GetFloat("Angle"));
            wr.Write(anim.GetFloat("Extension"));
            wr.Write(anim.GetCurrentAnimatorStateInfo(0).normalizedTime);
            wr.Write(pose.hammerMeshHub.localEulerAngles.z);
            wr.Write(pose.hammerMeshHub.position.z);
            wr.Write(pose.dudeMeshHub.position.z);
            wr.Write(pose.center.position.x);
            wr.Write(pose.center.position.y);
            wr.Write(Time.deltaTime);
            var bones = new List<Transform>();
            for (Transform t = pose.rightHandGripCenter; t != null; t = t.parent)
            {
                bones.Add(t);
            }
            wr.Write(bones.Count);
            foreach (Transform t in bones)
            {
                byte[] name = Encoding.UTF8.GetBytes(t.name);
                wr.Write(name.Length);
                wr.Write(name);
                Vector3 p = t.localPosition, scale = t.localScale;
                Quaternion q = t.localRotation;
                foreach (float v in new[] { p.x, p.y, p.z, q.x, q.y, q.z, q.w, scale.x, scale.y, scale.z })
                {
                    wr.Write(v);
                }
            }
            wr.Flush();
        }

        void WriteCranes()
        {
            var field = typeof(CraneMove).GetField("initialPos", BindingFlags.NonPublic | BindingFlags.Instance);
            CraneMove[] cranes = FindObjectsOfType<CraneMove>();
            wr.Write(cranes.Length);
            foreach (CraneMove c in cranes)
            {
                var p = (Vector2)field.GetValue(c);
                wr.Write(((IntPtr)cachedPtr.GetValue(c.GetComponent<Rigidbody2D>())).ToInt64());
                wr.Write(p.x);
                wr.Write(p.y);
            }
            wr.Flush();
        }

        // per script: i64 its GameObject, i64 own collider, u8 slide, static and sliding friction and bounciness, i64 own Rigidbody2D, then
        // its collisionPoints: i32 count, per entry i64 key collider, i32 n, n point xy; last the Terrain layer
        void WriteContactScripts()
        {
            var pot = FindObjectOfType<PotSounds>();
            var hammer = FindObjectOfType<HammerCollisions>();
            WriteContactScript(pot, pot.bottomCol, pot.potRB, pot.staticFriction, pot.slidingFriction);
            WriteContactScript(hammer, Traverse.Create(hammer).Field("myCollider").GetValue<Collider2D>(),
                               Traverse.Create(hammer).Field("tip").GetValue<Rigidbody2D>(), hammer.staticFriction,
                               hammer.slidingFriction);
            wr.Write(LayerMask.NameToLayer("Terrain"));
            wr.Flush();
        }

        void WriteContactScript(MonoBehaviour s, Collider2D own, Rigidbody2D rb, PhysicsMaterial2D still,
                                PhysicsMaterial2D sliding)
        {
            wr.Write(Native(s.gameObject));
            wr.Write(Native(own));
            wr.Write(Traverse.Create(s).Field("slide").GetValue<bool>());
            wr.Write(still.friction);
            wr.Write(still.bounciness);
            wr.Write(sliding.friction);
            wr.Write(sliding.bounciness);
            wr.Write(Native(rb));
            var points = Traverse.Create(s).Field("collisionPoints").GetValue<Dictionary<Collider2D, ContactPoint2D[]>>();
#if NEW_UNITY
            var touching = new ContactPoint2D[32];
            Array.Resize(ref touching, own.GetContacts(touching));
#endif
            wr.Write(points.Count);
            foreach (KeyValuePair<Collider2D, ContactPoint2D[]> e in points)
            {
                ContactPoint2D[] held = e.Value;
#if NEW_UNITY
                // from 1.60 every entry is one shared array with stale slots, so ask the physics engine instead
                held = Array.FindAll(touching, p => p.collider == e.Key || p.otherCollider == e.Key);
#endif
                wr.Write(Native(e.Key));
                wr.Write(held.Length);
                foreach (ContactPoint2D p in held)
                {
                    wr.Write(p.point.x);
                    wr.Write(p.point.y);
                }
            }
        }

        void WriteLocals()
        {
            float[] now = Locals();
            for (int i = 0; i < bodies.Length; i++)
            {
                wr.Write(((IntPtr)cachedPtr.GetValue(bodies[i])).ToInt64());
                for (int k = 0; k < 10; k++)
                {
                    wr.Write(now[10 * i + k]);
                }
                for (int k = 0; k < 10; k++)
                {
                    wr.Write(afterPhysics[10 * i + k]);
                }
                for (int k = 0; k < 4; k++)
                {
                    wr.Write(afterBodies[4 * i + k]);
                }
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
