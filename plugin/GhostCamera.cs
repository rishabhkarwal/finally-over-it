using System;
using System.Collections;
using System.Linq;
using UnityEngine;

namespace Goi
{
    // Four views of a race, on keys 1 to 4: you, the ghost, whichever leads, or both by zooming out.
    // The game's camera script keeps its own path: this moves the camera only while a frame is drawn, then puts it back.
    sealed class GhostCamera : MonoBehaviour
    {
        static readonly string[] MODES = { "you", "ghost", "leader", "both" };
        // seconds of lead before the view changes hands, so that a close race doesn't swing it to and fro
        const float LEAD = 0.3f;
        // the climber and the hammer reach this far from the pot, in metres; wider than WIDEST they are specks
        const float REACH = 4f, WIDEST = 20f;

        CameraControl control;
        Camera main;
        Camera[] backgrounds;
        float[] tangents;
        // the game's scripts that place or colour the background by where the camera is
        Action[] followers;
        Transform subtitles;
        Vector3 subtitlesPlace;
        Transform sky;
        Vector3 skyScale;
        float normalSize;
        float floor;
        int mode;
        bool ghostLeads;
        bool apart;
        readonly Ease share = new Ease();
        readonly Ease zoom = new Ease();
        Vector3 own;
        bool moved;
        GUIStyle style;

        void Awake()
        {
            control = FindObjectOfType<CameraControl>();
            main = Camera.main;
            backgrounds = Camera.allCameras.Where(c => !c.orthographic && c.targetTexture == null).ToArray();
            tangents = backgrounds.Select(c => Mathf.Tan(c.fieldOfView * Mathf.Deg2Rad / 2f)).ToArray();
            followers = FindObjectsOfType<Parallax>().Select(p => Script(p, "LateUpdate"))
                .Concat(FindObjectsOfType<FogControl>().Select(f => Script(f, "Update"))).ToArray();
            subtitles = Camera.allCameras.Single(c => c.name == "UICamera").transform;
            subtitlesPlace = subtitles.localPosition;
            sky = GameObject.Find("Sky").transform;
            skyScale = sky.localScale;
            normalSize = main.orthographicSize;
            // the game keeps this much of the view above the bottom of the water
            floor = control.water.GetComponent<MeshRenderer>().bounds.max.y - 2f;
            // the hands' animation moves the hammer in the physics, and must not stop when the climber is out of view
            foreach (var a in FindObjectsOfType<Animator>())
            {
                a.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            }
            StartCoroutine(PutBack());
        }

        static Action Script(object script, string method) =>
            (Action)Delegate.CreateDelegate(typeof(Action), script, method);

        void Update()
        {
            for (int i = 0; i < MODES.Length; i++)
            {
                if (Input.GetKeyDown(KeyCode.Alpha1 + i) || Input.GetKeyDown(KeyCode.Keypad1 + i))
                {
                    mode = i;
                }
            }
        }

        // before the first camera draws; ghostView is the middle of the ghost's path around now, lead the ghost's in seconds
        internal void Aim(Vector2 you, Vector2 ghost, Vector2 ghostView, float lead)
        {
            own = control.transform.position;
            ghostView.y = Mathf.Max(floor + normalSize, ghostView.y);
            ghostLeads = ghostLeads ? lead > -LEAD : lead > LEAD;

            float fit = Need(you - ghost, 0.5f) + REACH;
            apart = fit > (apart ? 0.7f * WIDEST : WIDEST);
            bool both = mode == 3 && !apart;
            float goal = both ? 0.5f : mode == 1 || (mode == 2 && ghostLeads) ? 1f : 0f;
            // a long way between the two views takes longer
            float slow = Mathf.Lerp(0.15f, 0.3f, Vector2.Distance(own, ghostView) / 60f);
            float part = share.To(goal, slow);
            Vector2 at = Vector2.Lerp(own, ghostView, part);
            // and pulls back, to keep what it is heading for in sight
            float away = Need(ghostView - (Vector2)own, Mathf.Abs(goal - part));
            float wanted = Mathf.Clamp((both ? fit : normalSize) + away, normalSize, WIDEST);
            // eased as a ratio, so that zooming in and out look equally fast
            float size = normalSize * Mathf.Exp(zoom.To(Mathf.Log(wanted / normalSize), 0.12f));
            at.y = Mathf.Max(floor + size, at.y);
            Vector3 text = subtitles.position;
            Show(new Vector3(at.x, at.y, own.z), size);
            // the subtitles are already laid out in front of their camera, so it stays
            subtitles.position = text;
            foreach (var follow in followers)
            {
                follow();
            }
            moved = true;
        }

        // half the height of a view that reaches this part of the gap from its middle
        float Need(Vector2 gap, float part) => part * Mathf.Max(Mathf.Abs(gap.y), Mathf.Abs(gap.x) / main.aspect);

        IEnumerator PutBack()
        {
            var drawn = new WaitForEndOfFrame();
            while (true)
            {
                yield return drawn;
                if (moved)
                {
                    Show(own, normalSize);
                    subtitles.localPosition = subtitlesPlace;
                    moved = false;
                }
            }
        }

        void Show(Vector3 at, float height)
        {
            control.transform.position = at;
            main.orthographicSize = height;
            // the sky is a flat picture just wider than the normal view
            sky.localScale = skyScale * (height / normalSize);
            for (int i = 0; i < backgrounds.Length; i++)
            {
                backgrounds[i].fieldOfView = 2f * Mathf.Rad2Deg * Mathf.Atan(tangents[i] * height / normalSize);
            }
        }

        void OnGUI()
        {
            if (style == null)
            {
                style = new GUIStyle(GUI.skin.label) { fontSize = 14, alignment = TextAnchor.UpperRight, richText = true, wordWrap = false };
            }
            string text = "";
            for (int i = 0; i < MODES.Length; i++)
            {
                string key = "[" + (i + 1) + "] " + MODES[i];
                text += (i == 0 ? "" : "   ") + (i == mode ? "<color=white>" + key + "</color>" : key);
            }
            GUI.color = new Color(1f, 1f, 1f, 0.9f);
            style.normal.textColor = new Color(0.65f, 0.65f, 0.65f);
            GUI.Label(new Rect(Screen.width - 416, 12, 400, 24), text, style);
        }

        // four short lags in a row: starts and ends gently, never overshoots
        sealed class Ease
        {
            readonly float[] stages = new float[4];

            internal float To(float target, float lag)
            {
                float step = 1f - Mathf.Exp(-Time.deltaTime / lag);
                for (int i = 0; i < stages.Length; i++)
                {
                    target = stages[i] += step * (target - stages[i]);
                }
                return target;
            }
        }
    }
}
