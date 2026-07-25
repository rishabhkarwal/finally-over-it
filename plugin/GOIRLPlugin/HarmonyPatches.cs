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
        static float _lastPx    = float.MaxValue;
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

        static int _logStep = 0;

        // restart the recording: truncate record.log, rewrite the header and reset the counters; human play only
        static void RestartLog()
        {
            if (_log != null) { _log.Flush(); _log.Close(); _log = null; }
            _logStep      = 0;
            _logStartTime = -1f;
            _logMaxHeight = float.MinValue;
            _lastPy = _lastPx = _lastAngle = _lastExt = float.MaxValue;
            OpenLog();  // append:false truncates and writes the header
            GOIRLPlugin.Log.LogInfo("record.log CLEARED — new run recording from step 0");
        }

        static void OpenLog()
        {
            if (_log != null) return;
            string path = Path.Combine(Paths.BepInExRootPath, "record.log");
            _log = new StreamWriter(path, append: false) { AutoFlush = true };
            // full observation, so BC trains on what the agent sees, terrain sensors included
            var hdr = new System.Text.StringBuilder(
                "step,game_time,elapsed,px,py,vx,vy,hammer_angle,hammer_angvel,hammer_ext,hammer_ext_vel,max_height,delta_py,delta_px,done");
            hdr.Append(",tip_x,tip_y,hammer_touching,pot_grounded");
            for (int i = 0; i < TERRAIN_RAYS; i++) hdr.Append(",terrain").Append(i);
            for (int i = 0; i < TERRAIN_RAYS; i++) hdr.Append(",normal").Append(i);
            for (int i = 0; i < TIP_RAYS; i++)     hdr.Append(",tip_ray").Append(i);
            _log.WriteLine(hdr.ToString());
            _logStep = 0;
        }

        static float _logStartTime = -1f;
        static float _logMaxHeight = float.MinValue;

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

            float px     = instance.transform.position.x;
            float angvel = instance.hj.jointSpeed;
            float extVel = instance.sj.jointSpeed;
            float t      = Time.time;

            if (_logStartTime < 0f) _logStartTime = t;
            if (py > _logMaxHeight) _logMaxHeight = py;

            float deltaPy = _lastPy == float.MaxValue ? 0f : py - _lastPy;
            float deltaPx = _lastPx == float.MaxValue ? 0f : px - _lastPx;

            // hammer body velocity, as in the RL obs
            float vx = 0f, vy = 0f;
            var rb = GetHammerRb();
            if (rb != null) { vx = rb.velocity.x; vy = rb.velocity.y; }

            // sample the same sensors as the RL obs
            SampleTerrain(instance);
            SampleTip(instance);
            var tip = GetTipPosition(instance);
            var row = new System.Text.StringBuilder(512);
            row.Append($"{_logStep},{t:F3},{(t - _logStartTime):F3},{px:F4},{py:F4},{vx:F4},{vy:F4},{angle:F2},{angvel:F2},{ext:F4},{extVel:F4},{_logMaxHeight:F4},{deltaPy:F4},{deltaPx:F4},false");
            row.Append($",{tip.x:F4},{tip.y:F4},{(_hammerTouching?1:0)},{(_potGrounded?1:0)}");
            for (int i = 0; i < TERRAIN_RAYS; i++) row.Append(',').Append(_terrain[i].ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
            for (int i = 0; i < TERRAIN_RAYS; i++) row.Append(',').Append(_terrainNrm[i].ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
            for (int i = 0; i < TIP_RAYS; i++)     row.Append(',').Append(_tipRays[i].ToString("F4", System.Globalization.CultureInfo.InvariantCulture));
            _log.WriteLine(row.ToString());
            _logStep++;

            _lastPy    = py;
            _lastPx    = px;
            _lastAngle = angle;
            _lastExt   = ext;
        }

        static int _framesSinceStart = 0;

        static void Prefix(PlayerControl __instance)
        {
            // capture the game's own start pose once the scene settles; every reset snaps back to it
            if (!_canonicalCaptured && GOIRLPlugin.InGame)
            {
                _framesSinceStart++;
                if (_framesSinceStart > 30) CaptureCanonicalPose(__instance);
            }

            if (!GOIRLPlugin.ClientConnected) return;
            CacheFields();

            if (_settleFrames > 0)
            {
                HoldResetPose(__instance);
                _settleFrames--;
                return;
            }

            _pauseInputTimer?.SetValue(__instance, 0f);
            _inputsToSkip?.SetValue(__instance, 0);
            _mouseSnap?.SetValue(__instance, false);
        }

        static void Postfix(PlayerControl __instance)
        {
            if (!GOIRLPlugin.ClientConnected)
            {
                // R clears record.log and starts a fresh run; human play only
                if (Input.GetKeyDown(KeyCode.R)) RestartLog();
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

            var tipPos = GetTipPosition(__instance);
            obs.tip_x = tipPos.x;
            obs.tip_y = tipPos.y;

            var hammerRb = GetHammerRb();
            if (hammerRb != null)
            {
                obs.vx = hammerRb.velocity.x;
                obs.vy = hammerRb.velocity.y;
            }

            float prevMax = GOIRLPlugin.LatestObs?.max_height ?? obs.py;
            obs.max_height = Math.Max(prevMax, obs.py);
            PatchOpenGift.Triggered = false;

            // publish the first obs only after the settle window; SpawnOverride stays set, as clearing it raced the next reset
            if (_settleFrames == 1)
                HoldResetPose(__instance);

            // an overlap query on the live collider, since tip_y misses a snap through the platform a frame later
            obs.hammer_stuck = IsHammerWedged();
            obs.wedge_depth  = LastWedgeDepth;
            SampleTerrain(__instance);
            SampleTip(__instance);

            // keep lifting the hammer clear for a while after release; the zig-zag stage sinks it 0.25 units otherwise
            if (obs.hammer_stuck && _postResetLifts > 0)
            {
                _postResetLifts--;
                var rb = GetHammerRb();
                if (rb != null)
                {
                    LiftHammerClear(rb);
                    obs.hammer_stuck = IsHammerWedged();
                    obs.wedge_depth  = LastWedgeDepth;
                }
            }

            // no obs during settle, and LatestObs keeps DoReset's value; the collider stays off until settle ends, or the snapping hammer flings
            if (_settleFrames > 0) return;

            // re-enable the collider only when the hammer is clear and at rest; a still-wedged spawn goes back to the env, which retries
            if (_hammerCollider != null && !_hammerCollider.enabled && !obs.hammer_stuck)
            {
                bool atRest = _hammerRb == null
                    || (_hammerRb.velocity.sqrMagnitude < 0.04f
                        && _hammerRb.angularVelocity * _hammerRb.angularVelocity < 4f);
                if (atRest)
                    _hammerCollider.enabled = true;
            }

            SplitsHud.Sample(obs.px, obs.py, Time.time - GOIRLPlugin.EpisodeStartTime);

            GOIRLPlugin.LatestObs = obs;
            GOIRLPlugin.ObsReady  = true;

            while (!GOIRLPlugin.ActionReady)
                System.Threading.Thread.Sleep(0);
        }

        static Rigidbody2D       _hammerRb;
        static PolygonCollider2D _hammerCollider;
        internal static int      _settleFrames = 0;
        // snapping with collisions live settles almost at once, and a 2 s settle dominated ~20-step episodes
        const    int             SETTLE_FRAMES = 30;
        static float             _resetPX = -44.292595f;
        static float             _resetPY = -2.4218144f;
        static Vector3           _prePinPlayerPos;

        // lifts per reset, bounded so a hammer resting on terrain later is never nudged
        static int _postResetLifts = 0;
        const int  POST_RESET_LIFTS = 60;

        // the game's own fresh-start hammer pose, measured once and reused for every reset
        static Vector2 _canonicalHammerOffset;
        static float   _canonicalHammerRotation;
        static bool    _canonicalCaptured = false;

        internal static void CaptureCanonicalPose(PlayerControl instance)
        {
            if (_canonicalCaptured) return;
            var hammerRb = GetHammerRb();
            if (hammerRb == null) return;
            _canonicalHammerOffset   = hammerRb.position - (Vector2)instance.transform.position;
            _canonicalHammerRotation = hammerRb.rotation;
            _canonicalCaptured       = true;
            GOIRLPlugin.Log.LogInfo(
                $"canonical hammer pose: offset=({_canonicalHammerOffset.x:F4},{_canonicalHammerOffset.y:F4}) "
                + $"rot={_canonicalHammerRotation:F3}");
        }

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
                if (field == null) return null;
                if (field.IsStatic)
                {
                    _hammerRb = field.GetValue(null) as Rigidbody2D;
                }
                else
                {
                    var saviourInst = UnityEngine.Object.FindObjectOfType<Saviour>();
                    if (saviourInst != null)
                        _hammerRb = field.GetValue(saviourInst) as Rigidbody2D;
                }
            }
            catch { }
            return _hammerRb;
        }

        static void HoldResetPose(PlayerControl instance)
        {
            // capture before moving the player, so the hammer moves by the same delta
            _prePinPlayerPos = instance.transform.position;
            instance.transform.position = new Vector3(_resetPX, _resetPY, 0f);

            var bodyRb = instance.GetComponent<Rigidbody2D>();
            if (bodyRb != null)
            {
                bodyRb.velocity = Vector2.zero;
                bodyRb.angularVelocity = 0f;
            }

            try
            {
                var limits = instance.sj.limits;
                limits.min = -0.36f;
                limits.max = 0.70f;
                instance.sj.limits = limits;
                instance.sj.useLimits = true;

                // disable the joint motors and zero their speeds, or stale targets fling the pot on ~75% of resets
                var sm = instance.sj.motor; sm.motorSpeed = 0f; instance.sj.motor = sm;
                instance.sj.useMotor = false;
                var hm = instance.hj.motor; hm.motorSpeed = 0f; instance.hj.motor = hm;
                instance.hj.useMotor = false;
            }
            catch { }

            // snap to the canonical offset; carrying the last offset drifted ~0.0015 units lower per reset
            var hammerRb = GetHammerRb();
            if (hammerRb != null && _canonicalCaptured)
            {
                // lift the hammer out after placing it: on slopes the flat-start offset buries it 0.23-0.38 deep
                var target = new Vector2(_resetPX, _resetPY) + _canonicalHammerOffset;
                hammerRb.position = target;
                hammerRb.rotation = _canonicalHammerRotation;
                hammerRb.velocity = Vector2.zero;
                hammerRb.angularVelocity = 0f;
                Physics2D.SyncTransforms();
                LiftHammerClear(hammerRb);
            }
            else if (hammerRb != null)
            {
                // no canonical pose yet, so carry the offset
                hammerRb.position += (Vector2)(new Vector3(_resetPX, _resetPY, 0f) - _prePinPlayerPos);
                hammerRb.velocity = Vector2.zero;
                hammerRb.angularVelocity = 0f;
            }

            Physics2D.SyncTransforms();

            try
            {
                var saviourInst = UnityEngine.Object.FindObjectOfType<Saviour>();
                var cursorRb = AccessTools.Field(typeof(Saviour), "cursor")?.GetValue(saviourInst) as Rigidbody2D;
                if (cursorRb != null)
                {
                    cursorRb.position = GetTipPosition(instance);
                    cursorRb.velocity = Vector2.zero;
                    cursorRb.angularVelocity = 0f;
                }
            }
            catch { }

            Physics2D.SyncTransforms();
        }

        // true only when the hammer penetrates static geometry; resting contacts have separation >= 0
        const float WEDGE_DEPTH = -0.05f;

        // push the hammer out along the contact normal by the reported overlap, so any terrain shape works
        static void LiftHammerClear(Rigidbody2D hammerRb, int passes = 12)
        {
            if (_hammerCollider == null) return;
            var filter = new ContactFilter2D { useTriggers = false };
            filter.SetLayerMask(Physics2D.GetLayerCollisionMask(_hammerCollider.gameObject.layer));
            var results = new Collider2D[8];

            for (int pass = 0; pass < passes; pass++)
            {
                var push = Vector2.zero;
                int count = _hammerCollider.OverlapCollider(filter, results);
                for (int i = 0; i < count; i++)
                {
                    var other = results[i];
                    if (other == null) continue;
                    if (other.transform.IsChildOf(_hammerCollider.transform.root)) continue;

                    var dist = _hammerCollider.Distance(other);
                    if (!dist.isValid || dist.distance >= 0f) continue;
                    // normal points from the hammer toward the other collider
                    push += -dist.normal * (-dist.distance + 0.01f);
                }

                if (push == Vector2.zero) return;
                hammerRb.position += push;
                hammerRb.velocity = Vector2.zero;
                hammerRb.angularVelocity = 0f;
                Physics2D.SyncTransforms();
            }
        }

        // deepest penetration on the last query, 0 when clear
        internal static float LastWedgeDepth = 0f;

        static bool IsHammerWedged()
        {
            LastWedgeDepth = 0f;
            // OverlapCollider works on a disabled collider, which the settle flow needs, so no early-out on !enabled
            if (_hammerCollider == null) return false;
            try
            {
                var filter = new ContactFilter2D { useTriggers = false };
                filter.SetLayerMask(Physics2D.GetLayerCollisionMask(_hammerCollider.gameObject.layer));
                var results = new Collider2D[8];
                int count = _hammerCollider.OverlapCollider(filter, results);
                for (int i = 0; i < count; i++)
                {
                    var other = results[i];
                    if (other == null) continue;
                    // skip the player rig; only terrain counts
                    if (other.transform.IsChildOf(_hammerCollider.transform.root)) continue;

                    var dist = _hammerCollider.Distance(other);
                    if (!dist.isValid) continue;
                    if (dist.distance < LastWedgeDepth) LastWedgeDepth = dist.distance;
                    if (dist.distance < WEDGE_DEPTH) return true;
                }
            }
            catch { }
            return false;
        }

        // fan of rays from the pot reporting normalised distance to terrain (1.0 open, toward 0.0 near)
        // 32 rays 11.25 deg apart; at 16 a ledge could hide in a 4.68-unit gap at full range
        // must match TERRAIN_RAYS in environment.py
        internal const int   TERRAIN_RAYS   = 32;
        // 12 units, about four pot widths; at 6 most rays read a saturated 1.0 on the start platform
        internal const float TERRAIN_RANGE  = 12.0f;
        static readonly float[] _terrain    = new float[TERRAIN_RAYS];
        // surface angle at each hit, since distance alone can't tell a floor from a wall
        static readonly float[] _terrainNrm = new float[TERRAIN_RAYS];
        // the tip hooks geometry, and the pot-centred fan says nothing about what it will catch
        internal const int   TIP_RAYS  = 8;
        internal const float TIP_RANGE = 3.0f;
        static readonly float[] _tipRays = new float[TIP_RAYS];
        static bool _hammerTouching = false;
        static bool _potGrounded    = false;
        // fan heading, so the policy can recover world orientation
        static float _terrainHeading = 0f;
        // debug overlay: one LineRenderer per ray, built only when BepInEx/show_rays.txt exists
        static LineRenderer[] _rayViz;
        static bool _vizChecked = false;
        static bool _vizEnabled = false;
        static Material _vizMat;
        static int _terrainMask = 0;
        static bool _terrainMaskReady = false;

        static void SampleTerrain(PlayerControl instance)
        {
            EnsureRayViz();
            if (!_terrainMaskReady)
            {
                // the hammer's collision mask is exactly the terrain the pot must negotiate
                CacheHammerCollider(instance);
                int layer = _hammerCollider != null
                    ? _hammerCollider.gameObject.layer
                    : instance.gameObject.layer;
                _terrainMask = Physics2D.GetLayerCollisionMask(layer);
                _terrainMaskReady = true;
            }

            Vector2 origin = instance.transform.position;

            // cast relative to the hammer, so a terrain pattern reads the same at any orientation
            float baseAng = instance.hj.jointAngle * Mathf.Deg2Rad;
            _terrainHeading = baseAng;

            if (_vizEnabled && _originMark != null)
            {
                // magenta cross at the sensor's world position
                _originMark.SetPosition(0, new Vector3(origin.x - 0.6f, origin.y, -2f));
                _originMark.SetPosition(1, new Vector3(origin.x + 0.6f, origin.y, -2f));
            }
            for (int i = 0; i < TERRAIN_RAYS; i++)
            {
                float ang = baseAng + RayOffset(i);
                var dir = new Vector2(Mathf.Cos(ang), Mathf.Sin(ang));

                float best = TERRAIN_RANGE;
                float bestNrm = 0.5f;  // 0.5 means no hit
                var hits = Physics2D.RaycastAll(origin, dir, TERRAIN_RANGE, _terrainMask);
                for (int h = 0; h < hits.Length; h++)
                {
                    var col = hits[h].collider;
                    if (col == null) continue;
                    // ignore the player rig
                    if (col.transform.IsChildOf(instance.transform.root)) continue;
                    if (col.attachedRigidbody != null
                        && col.attachedRigidbody.bodyType != RigidbodyType2D.Static) continue;
                    if (hits[h].distance < best)
                    {
                        best = hits[h].distance;
                        // angle from straight up: 1.0 floor, 0.5 wall, 0.0 ceiling
                        float d = Vector2.Dot(hits[h].normal, Vector2.up);
                        bestNrm = (d + 1f) * 0.5f;
                    }
                }
                _terrain[i] = best / TERRAIN_RANGE;
                _terrainNrm[i] = bestNrm;

                if (_vizEnabled && _rayViz != null && _rayViz[i] != null)
                {
                    var lr = _rayViz[i];
                    Vector3 a = origin;
                    Vector3 b = origin + dir * best;
                    a.z = -1f; b.z = -1f;              // in front of the sprites
                    lr.SetPosition(0, a);
                    lr.SetPosition(1, b);
                    // green when nothing is in range, red as a surface closes in
                    float t = _terrain[i];
                    var col = Color.Lerp(Color.red, Color.green, t);
                    lr.startColor = col; lr.endColor = col;
                }
            }
        }

        static LineRenderer _originMark;

        static int _vizRecheck = 0;

        static void EnsureRayViz()
        {
            // re-read the marker about once a second, so the overlay can toggle while running
            if (_vizChecked && (_vizRecheck++ % 120) != 0) return;
            bool wanted;
            try
            {
                wanted = System.IO.File.Exists(
                    System.IO.Path.Combine(Paths.BepInExRootPath, "show_rays.txt"));
            }
            catch { wanted = false; }

            if (_vizChecked)
            {
                // already built, so just show or hide
                if (wanted != _vizEnabled)
                {
                    _vizEnabled = wanted;
                    if (_rayViz != null)
                        for (int i = 0; i < _rayViz.Length; i++)
                            if (_rayViz[i] != null) _rayViz[i].enabled = wanted;
                    if (_originMark != null) _originMark.enabled = wanted;
                    GOIRLPlugin.Log.LogInfo("terrain ray overlay " + (wanted ? "on" : "off"));
                }
                return;
            }
            if (!wanted) return;   // nothing built yet and not requested
            _vizChecked = true;
            try
            {
                _vizEnabled = true;

                _vizMat = new Material(Shader.Find("Sprites/Default"));
                _rayViz = new LineRenderer[TERRAIN_RAYS];
                for (int i = 0; i < TERRAIN_RAYS; i++)
                {
                    var go = new GameObject("GOIRLRay" + i);
                    UnityEngine.Object.DontDestroyOnLoad(go);
                    var lr = go.AddComponent<LineRenderer>();
                    lr.material      = _vizMat;
                    lr.useWorldSpace = true;
                    lr.positionCount = 2;
                    lr.startWidth    = 0.06f;
                    lr.endWidth      = 0.06f;
                    _rayViz[i] = lr;
                }
                var mgo = new GameObject("GOIRLOrigin");
                UnityEngine.Object.DontDestroyOnLoad(mgo);
                _originMark = mgo.AddComponent<LineRenderer>();
                _originMark.material      = _vizMat;
                _originMark.useWorldSpace = true;
                _originMark.positionCount = 2;
                _originMark.startWidth    = 0.25f;
                _originMark.endWidth      = 0.25f;
                _originMark.startColor    = Color.magenta;
                _originMark.endColor      = Color.magenta;
                GOIRLPlugin.Log.LogInfo("terrain ray overlay enabled");
            }
            catch (Exception e) { GOIRLPlugin.Log.LogWarning("ray viz: " + e.Message); }
        }

        // foveated layout: most rays in a cone around the hammer, so the agent aims its perception by swinging
        // 32 rays give ~4.3 deg in the cone, 27 deg in the periphery, against 11.2 deg evenly spaced
        internal const float FOVEA_HALF_DEG = 45f;
        internal const int   FOVEA_RAYS     = 22;

        internal static float RayOffset(int i)
        {
            if (i < FOVEA_RAYS)
            {
                float half = FOVEA_HALF_DEG * Mathf.Deg2Rad;
                return -half + (2f * half * i) / (FOVEA_RAYS - 1);
            }
            int   rear   = TERRAIN_RAYS - FOVEA_RAYS;
            int   j      = i - FOVEA_RAYS;
            float half2  = FOVEA_HALF_DEG * Mathf.Deg2Rad;
            float sweep  = (2f * Mathf.PI) - (2f * half2);
            return half2 + sweep * ((j + 0.5f) / rear);
        }

        // tip rays and contact flags, since this game is about hooking
        static void SampleTip(PlayerControl instance)
        {
            Vector2 tip = GetTipPosition(instance);
            for (int i = 0; i < TIP_RAYS; i++)
            {
                float a = _terrainHeading + (2f * Mathf.PI * i) / TIP_RAYS;
                var dir = new Vector2(Mathf.Cos(a), Mathf.Sin(a));
                float best = TIP_RANGE;
                var hits = Physics2D.RaycastAll(tip, dir, TIP_RANGE, _terrainMask);
                for (int h = 0; h < hits.Length; h++)
                {
                    var col = hits[h].collider;
                    if (col == null) continue;
                    if (col.transform.IsChildOf(instance.transform.root)) continue;
                    if (col.attachedRigidbody != null
                        && col.attachedRigidbody.bodyType != RigidbodyType2D.Static) continue;
                    if (hits[h].distance < best) best = hits[h].distance;
                }
                _tipRays[i] = best / TIP_RANGE;
            }

            // contact: a short probe under the pot and an overlap test on the hammer
            _potGrounded = Physics2D.Raycast(instance.transform.position, Vector2.down,
                                             1.4f, _terrainMask).collider != null;
            _hammerTouching = false;
            if (_hammerCollider != null && _hammerCollider.enabled)
            {
                var filter = new ContactFilter2D { useTriggers = false };
                filter.SetLayerMask(_terrainMask);
                var res = new Collider2D[4];
                int n = _hammerCollider.OverlapCollider(filter, res);
                for (int i = 0; i < n; i++)
                {
                    if (res[i] == null) continue;
                    if (res[i].transform.IsChildOf(instance.transform.root)) continue;
                    _hammerTouching = true; break;
                }
            }
        }

        internal static string ExtraSensorJson()
        {
            var ci = System.Globalization.CultureInfo.InvariantCulture;
            var sb = new System.Text.StringBuilder(256);
            sb.Append("\"terrain_normal\":[");
            for (int i = 0; i < TERRAIN_RAYS; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(_terrainNrm[i].ToString("F4", ci));
            }
            sb.Append("],\"tip_rays\":[");
            for (int i = 0; i < TIP_RAYS; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(_tipRays[i].ToString("F4", ci));
            }
            sb.Append("],\"hammer_touching\":").Append(_hammerTouching ? "true" : "false");
            sb.Append(",\"pot_grounded\":").Append(_potGrounded ? "true" : "false");
            return sb.ToString();
        }

        internal static float TerrainHeading { get { return _terrainHeading; } }

        internal static string TerrainJson()
        {
            var sb = new System.Text.StringBuilder(TERRAIN_RAYS * 7);
            sb.Append('[');
            for (int i = 0; i < TERRAIN_RAYS; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append(_terrain[i].ToString("F4",
                    System.Globalization.CultureInfo.InvariantCulture));
            }
            sb.Append(']');
            return sb.ToString();
        }

        static Vector2 GetTipPosition(PlayerControl instance)
        {
            try
            {
                var tip = AccessTools.Field(typeof(PlayerControl), "tip")?.GetValue(instance) as Transform;
                if (tip != null) return tip.position;
            }
            catch { }
            return new Vector2(_resetPX, _resetPY + 1.0f);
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

            _resetPX = GOIRLPlugin.SpawnOverride ? GOIRLPlugin.SpawnPX : -44.292595f;
            _resetPY = GOIRLPlugin.SpawnOverride ? GOIRLPlugin.SpawnPY : -2.4218144f;

            // set the position directly: ResetPlayerButNotDialogue loads async and overwrites it, often under water
            HoldResetPose(instance);

            // sync the broadphase now
            Physics2D.SyncTransforms();

            // stop coroutines on PlayerControl and Saviour, or the lake respawn moves the player to py=-13
            try { instance.StopAllCoroutines(); } catch { }
            try
            {
                var saviourInst = UnityEngine.Object.FindObjectOfType<Saviour>();
                if (saviourInst != null) saviourInst.StopAllCoroutines();
                var cursorRb = AccessTools.Field(typeof(Saviour), "cursor")?.GetValue(saviourInst) as Rigidbody2D;
                if (cursorRb != null) { cursorRb.velocity = Vector2.zero; cursorRb.angularVelocity = 0f; }
            }
            catch (Exception e) { Debug.LogWarning("[GOIRLPlugin] saviour reset: " + e.Message); }

            // arm pauseInputTimer for the whole settle window so the cursor-snap guard prevents free fall
            CacheFields();
            _pauseInputTimer?.SetValue(instance, 3f);

            // zero motor state carried from the last episode
            typeof(PlayerControl).GetField("mouseInput",           f)?.SetValue(instance, Vector2.zero);
            typeof(PlayerControl).GetField("oldMouse",             f)?.SetValue(instance, Vector2.zero);
            typeof(PlayerControl).GetField("mouseVelocityAverage", f)?.SetValue(instance, 0f);

            // collider off during placement and lift, so the solver never flings an overlap; re-enable only once clear
            CacheHammerCollider(instance);
            if (_hammerCollider != null) _hammerCollider.enabled = false;

            _settleFrames   = SETTLE_FRAMES;
            _postResetLifts = POST_RESET_LIFTS;

            // reset the HUD timer and anchor the expert clock at the spawn, or mid-map spawns read as ahead
            GOIRLPlugin.EpisodeStartTime = Time.time;
            SplitsHud.OnEpisodeReset(_resetPX, _resetPY);

            GOIRLPlugin.ObsReady    = false;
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
            // passthrough lets the real mouse through; checked before the lockout so the harness works
            if (GOIRLPlugin.Passthrough)
            {
                if (actionName == "mouseY") GOIRLPlugin.ActionReady = false;
                return true;
            }

            // agent-driven instances never see the real mouse, or a stray cursor corrupts training
            if (!GOIRLPlugin.ClientConnected)
            {
                if (GOIRLPlugin.MouseLockout
                    && (actionName == "mouseX" || actionName == "mouseY"))
                {
                    __result = 0f;
                    return false;
                }
                return true;
            }

            // feed neutral input during settle so the hammer can't overextend below the platform
            if (PatchPlayerControlFixedUpdate._settleFrames > 0)
            {
                if (actionName == "mouseX") { __result =  0f; return false; }
                if (actionName == "mouseY") { __result =  0f; return false; }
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

    // block the lake-fall respawn while an agent is connected; its async Load overwrites our reset
    [HarmonyPatch(typeof(Saviour), "ResetPlayerButNotDialogue")]
    static class PatchResetPlayerButNotDialogue
    {
        static bool Prefix() => !GOIRLPlugin.ClientConnected;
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
