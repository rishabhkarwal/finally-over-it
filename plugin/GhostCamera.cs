using System;
using System.Collections;
using System.Linq;
using UnityEngine;
#if NEW_UNITY
using Blur = UnityEngine.Rendering.PostProcessing.PostProcessVolume;
using BlurProfile = UnityEngine.Rendering.PostProcessing.PostProcessProfile;
#else
using Blur = UnityEngine.PostProcessing.PostProcessingBehaviour;
using BlurProfile = UnityEngine.PostProcessing.PostProcessingProfile;
#endif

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
        // beyond this half height the background would bend, so it stays
        const float BACKGROUND = 14f;
        // metres above the win over which the ending's stars come in
        const float FADE = 5f;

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
        // winning turns on the stars and the credits and turns off the foreground's blur, wherever the camera looks
        GravityControl ending;
        BlurProfile blur;
        // the stars are another flat picture
        Transform stars;
        Vector3 starsScale;
        Material starLight;
        float brightness;
        float winHeight;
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
        Film film;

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
            ending = FindObjectOfType<GravityControl>();
            blur = ending.fgCam.GetComponent<Blur>().profile;
            stars = ending.starNest.transform;
            starsScale = stars.localScale;
            starLight = stars.GetComponent<MeshRenderer>().sharedMaterial;
            // the game's own rule for the win
            winHeight = ending.GetComponent<BoxCollider2D>().bounds.max.y - 5f;
            normalSize = main.orthographicSize;
            // the game keeps this much of the view above the bottom of the water
            floor = control.water.GetComponent<MeshRenderer>().bounds.max.y - 2f;
            // the hands' animation moves the hammer in the physics, and must not stop when the climber is out of view
            foreach (var a in FindObjectsOfType<Animator>())
            {
                a.cullingMode = AnimatorCullingMode.AlwaysAnimate;
            }
            StartCoroutine(PutBack());
            film = Film.Begin(gameObject);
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

        // before the first camera draws; ghostView is the middle of the ghost's path around now, lead is in seconds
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
            if (film != null)
            {
                Vector3 shot = film.Next();
                at = shot;
                film.You = own;
                film.Ghost = ghost;
                size = shot.z;
            }
            at.y = Mathf.Max(floor + size, at.y);
            Vector3 text = subtitles.position;
            Show(new Vector3(at.x, at.y, own.z), size);
            // the subtitles are already laid out in front of their camera, so it stays
            subtitles.position = text;
            foreach (var follow in followers)
            {
                follow();
            }
            if (stars.gameObject.activeSelf)
            {
                brightness = starLight.GetFloat("_Brightness");
                float above = Mathf.Clamp01((at.y - winHeight) / FADE);
                ShowEnding(above);
                // not put back after the frame: Unity lays the credits out before the camera moves
                Transform credits = ending.creditsParent.Find(ending.creditsPrefab.name + "(Clone)");
                credits.localScale = above > 0f ? Vector3.one : Vector3.zero;
            }
            moved = true;
        }

        // how much of the ending's look a view gets: none below the win, where the other climber still is
        void ShowEnding(float part)
        {
            starLight.SetFloat("_Brightness", part * brightness);
            ending.fgCam.GetComponent<Blur>().profile = part > 0f ? ending.blurOffProfile : blur;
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
                    if (stars.gameObject.activeSelf)
                    {
                        ShowEnding(1f);
                    }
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
            stars.localScale = starsScale * (height / normalSize);
            for (int i = 0; i < backgrounds.Length; i++)
            {
                backgrounds[i].fieldOfView =
                    2f * Mathf.Rad2Deg * Mathf.Atan(tangents[i] * Mathf.Min(height, BACKGROUND) / normalSize);
            }
        }

        void OnGUI()
        {
            if (film != null)
            {
                film.Label(main);
                return;
            }
            if (style == null)
            {
                style = Hud.Text(14f, false, TextAnchor.UpperLeft);
            }
            string text = "";
            for (int i = 0; i < MODES.Length; i++)
            {
                string key = "[" + (i + 1) + "] " + MODES[i];
                text += (i == 0 ? "" : "   ") + (i == mode ? "<color=white>" + key + "</color>" : key);
            }
            GUI.color = new Color(1f, 1f, 1f, 0.9f);
            style.normal.textColor = new Color(0.65f, 0.65f, 0.65f);
            GUI.Label(new Rect(16f, 12f, 400f, 24f), text, style);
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
