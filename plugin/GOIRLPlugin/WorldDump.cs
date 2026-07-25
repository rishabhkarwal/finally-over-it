using System;
using System.Globalization;
using System.IO;
using System.Text;
using BepInEx;
using UnityEngine;

namespace GOIRLPlugin
{
    // one-shot world dump on BepInEx/dump_world.txt: writes BepInEx/world_dump.json, deletes the marker, never throws
    internal static class WorldDump
    {
        static bool _done;
        static int  _tick;

        static readonly CultureInfo CI = CultureInfo.InvariantCulture;

        // call every frame; stats the file only every ~120 frames
        internal static void Tick()
        {
            try
            {
                if (_done) return;
                if ((_tick++ % 120) != 0) return;

                string marker = Path.Combine(Paths.BepInExRootPath, "dump_world.txt");
                if (!File.Exists(marker)) return;

                _done = true;  // claim before the slow work
                try { DoDump(); }
                finally { try { File.Delete(marker); } catch { } }
            }
            catch (Exception e)
            {
                try { GOIRLPlugin.Log.LogWarning("WorldDump failed: " + e); } catch { }
            }
        }

        static void DoDump()
        {
            string path = Path.Combine(Paths.BepInExRootPath, "world_dump.json");
            using (var w = new StreamWriter(path, append: false, new UTF8Encoding(false)))
            {
                w.Write('{');
                WriteGlobals(w);
                w.Write(',');
                WriteRigidbodies(w);
                w.Write(',');
                WriteColliders(w);
                w.Write(',');
                WriteJoints(w);
                w.Write(',');
                WritePlayerControl(w);
                w.Write('}');
            }
            try { GOIRLPlugin.Log.LogInfo("WorldDump: wrote " + path); } catch { }
        }

        // helpers

        static string JStr(string s)
        {
            if (s == null) return "null";
            var sb = new StringBuilder(s.Length + 2);
            sb.Append('"');
            foreach (char c in s)
            {
                if (c == '"' || c == '\\') sb.Append('\\').Append(c);
                else if (c == '\n') sb.Append("\\n");
                else if (c == '\r') { }
                else sb.Append(c);
            }
            sb.Append('"');
            return sb.ToString();
        }

        static string F(float v) => v.ToString("R", CI);

        static string HierarchyPath(Transform t)
        {
            if (t == null) return "";
            var sb = new StringBuilder(64);
            var stack = new System.Collections.Generic.List<string>();
            while (t != null) { stack.Add(t.name); t = t.parent; }
            for (int i = stack.Count - 1; i >= 0; i--)
            {
                sb.Append(stack[i]);
                if (i > 0) sb.Append('/');
            }
            return sb.ToString();
        }

        // globals

        static void WriteGlobals(StreamWriter w)
        {
            w.Write("\"globals\":{");
            w.Write("\"gravity\":{\"x\":" + F(Physics2D.gravity.x) + ",\"y\":" + F(Physics2D.gravity.y) + "},");
            w.Write("\"velocityIterations\":" + Physics2D.velocityIterations + ",");
            w.Write("\"positionIterations\":" + Physics2D.positionIterations + ",");
            w.Write("\"velocityThreshold\":" + F(Physics2D.velocityThreshold) + ",");
            w.Write("\"defaultContactOffset\":" + F(Physics2D.defaultContactOffset) + ",");
            w.Write("\"baumgarteScale\":" + F(Physics2D.baumgarteScale) + ",");
            w.Write("\"baumgarteTOIScale\":" + F(Physics2D.baumgarteTOIScale) + ",");
            w.Write("\"fixedDeltaTime\":" + F(Time.fixedDeltaTime) + ",");
            w.Write("\"unityVersion\":" + JStr(Application.unityVersion) + ",");

            w.Write("\"layerNames\":[");
            for (int i = 0; i < 32; i++)
            {
                if (i > 0) w.Write(',');
                w.Write(JStr(LayerMask.LayerToName(i)));
            }
            w.Write("],");

            w.Write("\"ignoredLayerPairs\":[");
            bool first = true;
            for (int i = 0; i < 32; i++)
            {
                for (int j = i; j < 32; j++)
                {
                    bool ignored;
                    try { ignored = Physics2D.GetIgnoreLayerCollision(i, j); }
                    catch { ignored = false; }
                    if (!ignored) continue;
                    if (!first) w.Write(',');
                    first = false;
                    w.Write("[" + i + "," + j + "]");
                }
            }
            w.Write("]");
            w.Write('}');
        }

        // rigidbodies

        static void WriteRigidbodies(StreamWriter w)
        {
            w.Write("\"rigidbodies\":[");
            var bodies = UnityEngine.Object.FindObjectsOfType<Rigidbody2D>();
            try { GOIRLPlugin.Log.LogInfo("WorldDump: found " + bodies.Length + " Rigidbody2D, "
                + UnityEngine.Object.FindObjectsOfType<Collider2D>().Length + " Collider2D, "
                + UnityEngine.SceneManagement.SceneManager.sceneCount + " scenes"); } catch { }
            for (int idx = 0; idx < bodies.Length; idx++)
            {
                var rb = bodies[idx];
                if (idx > 0) w.Write(',');
                w.Write('{');
                w.Write("\"name\":" + JStr(rb.name) + ",");
                w.Write("\"instanceId\":" + rb.GetInstanceID() + ",");
                w.Write("\"path\":" + JStr(HierarchyPath(rb.transform)) + ",");
                w.Write("\"bodyType\":" + JStr(rb.bodyType.ToString()) + ",");
                w.Write("\"simulated\":" + (rb.simulated ? "true" : "false") + ",");
                w.Write("\"mass\":" + F(rb.mass) + ",");
                w.Write("\"inertia\":" + F(SafeInertia(rb)) + ",");
                var com = SafeCenterOfMass(rb);
                w.Write("\"centerOfMass\":{\"x\":" + F(com.x) + ",\"y\":" + F(com.y) + "},");
                w.Write("\"drag\":" + F(rb.drag) + ",");
                w.Write("\"angularDrag\":" + F(rb.angularDrag) + ",");
                w.Write("\"gravityScale\":" + F(rb.gravityScale) + ",");
                w.Write("\"collisionDetectionMode\":" + JStr(rb.collisionDetectionMode.ToString()) + ",");
                w.Write("\"interpolation\":" + JStr(rb.interpolation.ToString()) + ",");
                w.Write("\"constraints\":" + JStr(rb.constraints.ToString()) + ",");
                w.Write("\"position\":{\"x\":" + F(rb.position.x) + ",\"y\":" + F(rb.position.y) + "},");
                w.Write("\"rotation\":" + F(rb.rotation));
                w.Write('}');
            }
            w.Write(']');
        }

        static float SafeInertia(Rigidbody2D rb)
        {
            try { return rb.inertia; } catch { return 0f; }
        }

        static Vector2 SafeCenterOfMass(Rigidbody2D rb)
        {
            try { return rb.centerOfMass; } catch { return Vector2.zero; }
        }

        // colliders

        static void WriteColliders(StreamWriter w)
        {
            w.Write("\"colliders\":[");
            var cols = UnityEngine.Object.FindObjectsOfType<Collider2D>();
            for (int idx = 0; idx < cols.Length; idx++)
            {
                var c = cols[idx];
                if (idx > 0) w.Write(',');
                w.Write('{');
                w.Write("\"name\":" + JStr(c.name) + ",");
                w.Write("\"instanceId\":" + c.GetInstanceID() + ",");
                w.Write("\"path\":" + JStr(HierarchyPath(c.transform)) + ",");
                w.Write("\"type\":" + JStr(c.GetType().Name) + ",");
                w.Write("\"layer\":" + c.gameObject.layer + ",");
                w.Write("\"isTrigger\":" + (c.isTrigger ? "true" : "false") + ",");
                w.Write("\"enabled\":" + (c.enabled ? "true" : "false") + ",");
                w.Write("\"attachedRigidbodyId\":" + (c.attachedRigidbody != null ? c.attachedRigidbody.GetInstanceID().ToString(CI) : "null") + ",");
                w.Write("\"offset\":{\"x\":" + F(c.offset.x) + ",\"y\":" + F(c.offset.y) + "},");
                w.Write("\"density\":" + F(c.density) + ",");

                w.Write("\"sharedMaterial\":");
                var mat = c.sharedMaterial;
                if (mat == null) w.Write("null");
                else
                {
                    w.Write("{\"name\":" + JStr(mat.name) +
                            ",\"friction\":" + F(mat.friction) +
                            ",\"bounciness\":" + F(mat.bounciness) + "}");
                }
                w.Write(',');

                WriteGeometry(w, c);
                w.Write('}');
            }
            w.Write(']');
        }

        static void WriteGeometry(StreamWriter w, Collider2D c)
        {
            w.Write("\"transform\":{");
            w.Write("\"position\":{\"x\":" + F(c.transform.position.x) + ",\"y\":" + F(c.transform.position.y) + "},");
            w.Write("\"rotation\":" + F(c.transform.eulerAngles.z) + ",");
            var ls = c.transform.lossyScale;
            w.Write("\"lossyScale\":{\"x\":" + F(ls.x) + ",\"y\":" + F(ls.y) + "}");
            w.Write("},");

            if (c is PolygonCollider2D poly)
            {
                w.Write("\"pathCount\":" + poly.pathCount + ",");
                w.Write("\"paths\":[");
                for (int p = 0; p < poly.pathCount; p++)
                {
                    if (p > 0) w.Write(',');
                    var pts = poly.GetPath(p);
                    w.Write('[');
                    for (int i = 0; i < pts.Length; i++)
                    {
                        if (i > 0) w.Write(',');
                        w.Write("[" + F(pts[i].x) + "," + F(pts[i].y) + "]");
                    }
                    w.Write(']');
                }
                w.Write(']');
            }
            else if (c is BoxCollider2D box)
            {
                w.Write("\"size\":{\"x\":" + F(box.size.x) + ",\"y\":" + F(box.size.y) + "},");
                w.Write("\"edgeRadius\":" + F(box.edgeRadius));
            }
            else if (c is CircleCollider2D circ)
            {
                w.Write("\"radius\":" + F(circ.radius));
            }
            else if (c is EdgeCollider2D edge)
            {
                w.Write("\"edgeRadius\":" + F(edge.edgeRadius) + ",");
                var pts = edge.points;
                w.Write("\"points\":[");
                for (int i = 0; i < pts.Length; i++)
                {
                    if (i > 0) w.Write(',');
                    w.Write("[" + F(pts[i].x) + "," + F(pts[i].y) + "]");
                }
                w.Write(']');
            }
            else if (c is CapsuleCollider2D cap)
            {
                w.Write("\"size\":{\"x\":" + F(cap.size.x) + ",\"y\":" + F(cap.size.y) + "},");
                w.Write("\"direction\":" + JStr(cap.direction.ToString()));
            }
            else if (c is CompositeCollider2D comp)
            {
                w.Write("\"pathCount\":" + comp.pathCount + ",");
                w.Write("\"paths\":[");
                for (int p = 0; p < comp.pathCount; p++)
                {
                    if (p > 0) w.Write(',');
                    var pts = new Vector2[comp.GetPathPointCount(p)];
                    comp.GetPath(p, pts);
                    w.Write('[');
                    for (int i = 0; i < pts.Length; i++)
                    {
                        if (i > 0) w.Write(',');
                        w.Write("[" + F(pts[i].x) + "," + F(pts[i].y) + "]");
                    }
                    w.Write(']');
                }
                w.Write(']');
            }
            else
            {
                w.Write("\"paths\":null");
            }
        }

        // joints

        static void WriteJoints(StreamWriter w)
        {
            w.Write("\"joints\":[");
            var joints = UnityEngine.Object.FindObjectsOfType<Joint2D>();
            for (int idx = 0; idx < joints.Length; idx++)
            {
                var j = joints[idx];
                if (idx > 0) w.Write(',');
                w.Write('{');
                w.Write("\"name\":" + JStr(j.name) + ",");
                w.Write("\"instanceId\":" + j.GetInstanceID() + ",");
                w.Write("\"type\":" + JStr(j.GetType().Name) + ",");
                w.Write("\"ownerBodyId\":" + (j.attachedRigidbody != null ? j.attachedRigidbody.GetInstanceID().ToString(CI) : "null") + ",");
                w.Write("\"connectedBodyId\":" + (j.connectedBody != null ? j.connectedBody.GetInstanceID().ToString(CI) : "null") + ",");
                w.Write("\"enableCollision\":" + (j.enableCollision ? "true" : "false") + ",");
                w.Write("\"breakForce\":" + F(j.breakForce) + ",");
                w.Write("\"breakTorque\":" + F(j.breakTorque) + ",");

                if (j is AnchoredJoint2D aj)
                {
                    w.Write("\"anchor\":{\"x\":" + F(aj.anchor.x) + ",\"y\":" + F(aj.anchor.y) + "},");
                    w.Write("\"connectedAnchor\":{\"x\":" + F(aj.connectedAnchor.x) + ",\"y\":" + F(aj.connectedAnchor.y) + "},");
                }

                if (j is HingeJoint2D hinge)
                {
                    w.Write("\"useLimits\":" + (hinge.useLimits ? "true" : "false") + ",");
                    w.Write("\"limitsMin\":" + F(hinge.limits.min) + ",");
                    w.Write("\"limitsMax\":" + F(hinge.limits.max) + ",");
                    w.Write("\"useMotor\":" + (hinge.useMotor ? "true" : "false") + ",");
                    w.Write("\"motorSpeed\":" + F(hinge.motor.motorSpeed) + ",");
                    w.Write("\"maxMotorTorque\":" + F(hinge.motor.maxMotorTorque) + ",");
                    w.Write("\"jointAngle\":" + F(hinge.jointAngle));
                }
                else if (j is SliderJoint2D slider)
                {
                    w.Write("\"angle\":" + F(slider.angle) + ",");
                    w.Write("\"useLimits\":" + (slider.useLimits ? "true" : "false") + ",");
                    w.Write("\"limitsMin\":" + F(slider.limits.min) + ",");
                    w.Write("\"limitsMax\":" + F(slider.limits.max) + ",");
                    w.Write("\"useMotor\":" + (slider.useMotor ? "true" : "false") + ",");
                    w.Write("\"motorSpeed\":" + F(slider.motor.motorSpeed) + ",");
                    w.Write("\"maxMotorForce\":" + F(slider.motor.maxMotorTorque) + ",");
                    w.Write("\"jointTranslation\":" + F(slider.jointTranslation));
                }
                else
                {
                    // other Joint2D types get a placeholder, so the comma after connectedAnchor never dangles before '}'
                    w.Write("\"_other\":true");
                }
                w.Write('}');
            }
            w.Write(']');
        }

        // PlayerControl and Saviour fields: response curves live in asset data, so only a runtime dump recovers them

        static void WritePlayerControl(StreamWriter w)
        {
            w.Write("\"playerControl\":{");
            var pc = UnityEngine.Object.FindObjectOfType<PlayerControl>();
            if (pc == null)
            {
                w.Write("\"present\":false}");
                return;
            }
            w.Write("\"present\":true,");

            var f = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public
                  | System.Reflection.BindingFlags.Instance;

            w.Write("\"curves\":{");
            WriteCurveField(w, pc, "mouseCurve", f); w.Write(',');
            WriteCurveField(w, pc, "trackpadCurve", f); w.Write(',');
            WriteCurveField(w, pc, "stickCurve", f);
            w.Write("},");

            w.Write("\"primitiveFields\":");
            WritePrimitiveFields(w, pc, typeof(PlayerControl), f);
            w.Write(',');

            w.Write("\"saviour\":");
            var sav = UnityEngine.Object.FindObjectOfType<Saviour>();
            if (sav == null) w.Write("{\"present\":false}");
            else
            {
                w.Write("{\"present\":true,\"primitiveFields\":");
                WritePrimitiveFields(w, sav, typeof(Saviour), f);
                w.Write('}');
            }
            w.Write('}');
        }

        static void WriteCurveField(StreamWriter w, object instance, string fieldName, System.Reflection.BindingFlags flags)
        {
            w.Write(JStr(fieldName) + ":");
            try
            {
                var fi = instance.GetType().GetField(fieldName, flags);
                var curve = fi != null ? fi.GetValue(instance) as AnimationCurve : null;
                if (curve == null) { w.Write("null"); return; }

                w.Write('{');
                w.Write("\"preWrapMode\":" + JStr(curve.preWrapMode.ToString()) + ",");
                w.Write("\"postWrapMode\":" + JStr(curve.postWrapMode.ToString()) + ",");

                w.Write("\"keys\":[");
                var keys = curve.keys;
                for (int i = 0; i < keys.Length; i++)
                {
                    if (i > 0) w.Write(',');
                    var k = keys[i];
                    w.Write("{\"time\":" + F(k.time) + ",\"value\":" + F(k.value)
                        + ",\"inTangent\":" + F(k.inTangent) + ",\"outTangent\":" + F(k.outTangent) + "}");
                }
                w.Write("],");

                w.Write("\"samples\":[");
                for (int i = 0; i <= 300; i++)
                {
                    if (i > 0) w.Write(',');
                    float x = i * 0.01f;
                    w.Write(F(curve.Evaluate(x)));
                }
                w.Write(']');
                w.Write('}');
            }
            catch (Exception e)
            {
                w.Write("null");
                try { GOIRLPlugin.Log.LogWarning("WorldDump curve " + fieldName + ": " + e.Message); } catch { }
            }
        }

        // dump every primitive instance field up the hierarchy as name:value, to catch constants without listing names
        static void WritePrimitiveFields(StreamWriter w, object instance, Type type, System.Reflection.BindingFlags flags)
        {
            w.Write('{');
            bool first = true;
            var t = type;
            var seen = new System.Collections.Generic.HashSet<string>();
            while (t != null && t != typeof(object))
            {
                System.Reflection.FieldInfo[] fields;
                try { fields = t.GetFields(flags | System.Reflection.BindingFlags.DeclaredOnly); }
                catch { t = t.BaseType; continue; }

                foreach (var fi in fields)
                {
                    if (!seen.Add(fi.Name)) continue;
                    object val;
                    try { val = fi.GetValue(instance); } catch { continue; }

                    string jval;
                    if (val is float fv) jval = F(fv);
                    else if (val is double dv) jval = dv.ToString("R", CI);
                    else if (val is int iv) jval = iv.ToString(CI);
                    else if (val is bool bv) jval = bv ? "true" : "false";
                    else continue;  // primitives only

                    if (!first) w.Write(',');
                    first = false;
                    w.Write(JStr(fi.Name) + ":" + jval);
                }
                t = t.BaseType;
            }
            w.Write('}');
        }
    }
}
