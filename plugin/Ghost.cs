using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Goi
{
    // Records the climber and the loose objects through a run, and shows an earlier recording as see-through copies
    // without colliders.
    // A recording is a string naming the parts, then every EVERY frames each part's world position and rotation.
    // The shapes come from the running game. Both runs count frames from the same first move, a frame per physics step.
    sealed class Ghost : MonoBehaviour
    {
        const int EVERY = 4, FLOATS = 7;
        // poses in a second at 120 frames per second
        const int SECOND = 120 / EVERY;
        // metres and degrees
        const float APART = 0.05f, TURNED = 5f;
        static readonly string[] HAMMER = { "Handle", "PoleMiddle", "RetopoGroup1" };
        static readonly Color TINT = new Color(0.45f, 0.8f, 1f, 0.35f);

        // the climber's parts, then the loose objects'
        readonly List<Transform> parts = new List<Transform>();
        int climberParts;
        Transform[] copies;
        float[] poses;
        int poseCount;
        int pot;
        GhostCamera view;
        BinaryWriter record;
        Sounds sounds;
        int frame;
        int drawn = -1;

        // show may be empty
        internal void Begin(Transform climber, string show, string to)
        {
            var renderers = new List<Renderer>(climber.GetComponentsInChildren<Renderer>());
            Collect(renderers);
            climberParts = parts.Count;
            // the hat, the orange, the cup and the bucket on its rope
            var loose = new List<Rigidbody2D>(FindObjectsOfType<Rigidbody2D>());
            loose.RemoveAll(b => b.bodyType != RigidbodyType2D.Dynamic || b.transform.IsChildOf(climber));
            // Unity finds them in any order, and recordings must agree
            loose.Sort((a, b) => string.CompareOrdinal(a.name, b.name));
            foreach (var body in loose)
            {
                foreach (var r in body.GetComponentsInChildren<MeshRenderer>())
                {
                    // the bucket hangs below the other bodies of its rope
                    if (!renderers.Contains(r))
                    {
                        renderers.Add(r);
                    }
                }
            }
            foreach (var rope in FindObjectsOfType<SkinnedMeshRenderer>())
            {
                if (loose.Exists(b => System.Array.Exists(rope.bones, t => t.IsChildOf(b.transform))))
                {
                    renderers.Add(rope);
                }
            }
            Collect(renderers);
            string names = string.Join("\n", parts.ConvertAll(t => t.name).ToArray());
            // read before the recording starts, which may be to the same file
            if (show.Length > 0)
            {
                Load(show, names);
                Copy(renderers);
                pot = parts.FindIndex(t => t.name == "Mesh");
                view = gameObject.AddComponent<GhostCamera>();
            }
            sounds = new Sounds(climber, show, Path.ChangeExtension(to, ".sounds"));
            record = new BinaryWriter(File.Create(to));
            record.Write(names);
            // after every script has moved the climber
            Camera.onPreCull += Draw;
        }

        void Collect(List<Renderer> renderers)
        {
            foreach (var r in renderers)
            {
                var skin = r as SkinnedMeshRenderer;
                foreach (var t in skin != null ? skin.bones : r is MeshRenderer ? new[] { r.transform } : new Transform[0])
                {
                    if (!parts.Contains(t))
                    {
                        parts.Add(t);
                    }
                }
            }
        }

        void Load(string path, string names)
        {
            using (var file = new BinaryReader(File.OpenRead(path)))
            {
                if (file.ReadString() != names)
                {
                    throw new IOException(path + " was recorded with other parts");
                }
                int size = parts.Count * FLOATS;
                // a game closed while it wrote leaves part of a pose at the end
                poseCount = (int)((file.BaseStream.Length - file.BaseStream.Position) / (size * 4));
                if (poseCount == 0)
                {
                    throw new IOException(path + " holds no poses");
                }
                poses = new float[poseCount * size];
                for (int i = 0; i < poses.Length; i++)
                {
                    poses[i] = file.ReadSingle();
                }
            }
        }

        void Copy(List<Renderer> renderers)
        {
            copies = new Transform[parts.Count];
            for (int i = 0; i < copies.Length; i++)
            {
                copies[i] = new GameObject("ghost " + parts[i].name).transform;
                copies[i].localScale = parts[i].lossyScale;
            }
            foreach (var r in renderers)
            {
                var skin = r as SkinnedMeshRenderer;
                Renderer copy;
                if (skin != null)
                {
                    var made = new GameObject("ghost skin").AddComponent<SkinnedMeshRenderer>();
                    made.sharedMesh = skin.sharedMesh;
                    made.bones = System.Array.ConvertAll(skin.bones, b => copies[parts.IndexOf(b)]);
                    made.updateWhenOffscreen = true;
                    // the rope's ghost comes and goes with its lowest joint
                    made.transform.SetParent(made.bones[made.bones.Length - 1], false);
                    copy = made;
                }
                // the shadow is a flat square whose own texture gives it its shape
                else if (r is MeshRenderer && r.name != "Shadow" && r.GetComponent<MeshFilter>() != null)
                {
                    var at = copies[parts.IndexOf(r.transform)].gameObject;
                    at.AddComponent<MeshFilter>().sharedMesh = r.GetComponent<MeshFilter>().sharedMesh;
                    copy = at.AddComponent<MeshRenderer>();
                }
                else
                {
                    continue;
                }
                copy.gameObject.layer = r.gameObject.layer;
                copy.enabled = r.enabled;
                copy.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                copy.receiveShadows = false;
                // the body and the hammer are one shape each: where their own parts overlap, a pixel is still tinted once
                var tint = Tint(System.Array.IndexOf(HAMMER, r.name) < 0 ? 1 : 2);
                copy.sharedMaterials = System.Array.ConvertAll(r.sharedMaterials, _ => tint);
            }
        }

        // the interface's shader, which every build has: it blends, and it can mark the pixels it has drawn
        static Material Tint(int mark)
        {
            var tint = new Material(Shader.Find("UI/Default")) { color = TINT };
            tint.SetInt("_Stencil", mark);
            tint.SetInt("_StencilReadMask", mark);
            tint.SetInt("_StencilWriteMask", mark);
            tint.SetInt("_StencilComp", (int)UnityEngine.Rendering.CompareFunction.NotEqual);
            tint.SetInt("_StencilOp", (int)UnityEngine.Rendering.StencilOp.Replace);
            // hidden behind what is nearer, unlike the interface
            tint.SetInt("unity_GUIZTestMode", (int)UnityEngine.Rendering.CompareFunction.LessEqual);
            return tint;
        }

        // once a frame, however many cameras there are
        void Draw(Camera camera)
        {
            if (Time.frameCount == drawn)
            {
                return;
            }
            drawn = Time.frameCount;
            if (frame % EVERY == 0)
            {
                foreach (var t in parts)
                {
                    Vector3 p = t.position;
                    Quaternion q = t.rotation;
                    foreach (float v in new[] { p.x, p.y, p.z, q.x, q.y, q.z, q.w })
                    {
                        record.Write(v);
                    }
                }
                // the game is killed at the end of a run
                record.Flush();
            }
            if (copies != null)
            {
                int a = Mathf.Min(frame / EVERY, poseCount - 1), b = Mathf.Min(a + 1, poseCount - 1);
                float between = frame % EVERY / (float)EVERY;
                for (int i = 0; i < copies.Length; i++)
                {
                    int u = (a * copies.Length + i) * FLOATS, v = (b * copies.Length + i) * FLOATS;
                    copies[i].position = Vector3.Lerp(Position(u), Position(v), between);
                    copies[i].rotation = Quaternion.Slerp(Rotation(u), Rotation(v), between);
                    // a loose object has a ghost only while it is somewhere else in the other run
                    if (i >= climberParts)
                    {
                        copies[i].gameObject.SetActive((copies[i].position - parts[i].position).sqrMagnitude > APART * APART ||
                                                       Quaternion.Angle(copies[i].rotation, parts[i].rotation) > TURNED);
                    }
                }
                Vector2 you = parts[pot].position;
                float lead = (a - Nearest(you)) / (float)SECOND;
                view.Aim(you, copies[pot].position, Around(Mathf.Min(frame / (float)EVERY, poseCount - 1)), lead);
                sounds.Mix(you, copies[pot].position);
            }
            frame++;
            sounds.EndFrame();
        }

        // the ghost's path averaged over a second either side, fading out to the ends: smooth, and never behind the ghost
        Vector2 Around(float pose)
        {
            Vector2 sum = Vector2.zero;
            float weights = 0f;
            for (int i = Mathf.CeilToInt(pose) - SECOND; i < pose + SECOND; i++)
            {
                float near = Mathf.Cos((i - pose) / SECOND * Mathf.PI / 2f);
                sum += near * near * Pot(Mathf.Clamp(i, 0, poseCount - 1));
                weights += near * near;
            }
            return sum / weights;
        }

        Vector2 Pot(int pose) => Position((pose * copies.Length + pot) * FLOATS);

        // the pose of the ghost's run that passes closest to this place, which tells how far along the climb it is
        int Nearest(Vector2 place)
        {
            int nearest = 0;
            float least = float.MaxValue;
            for (int i = 0; i < poseCount; i++)
            {
                float far = (Pot(i) - place).sqrMagnitude;
                if (far < least)
                {
                    least = far;
                    nearest = i;
                }
            }
            return nearest;
        }

        Vector3 Position(int i) => new Vector3(poses[i], poses[i + 1], poses[i + 2]);

        Quaternion Rotation(int i) => new Quaternion(poses[i + 3], poses[i + 4], poses[i + 5], poses[i + 6]);

        void OnDestroy()
        {
            Camera.onPreCull -= Draw;
            if (record != null)
            {
                record.Close();
                sounds.Close();
            }
        }
    }
}
