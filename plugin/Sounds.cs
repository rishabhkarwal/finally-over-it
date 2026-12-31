using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using HarmonyLib;
using UnityEngine;

namespace Goi
{
    // Writes down every sound the climber makes, and plays an earlier run's sounds for its ghost.
    // A line is the frame since the first move, the clip and its volume, with tabs between.
    // In a race each climber is as loud as it is close to the middle of the view.
    sealed class Sounds
    {
        struct Sound
        {
            internal int Frame;
            internal AudioClip Clip;
            internal float Volume;
        }

        // how fast a climber fades away from the middle: 0.30 at the edge of the view, 0.01 at twice that
        const float FADE = 1.2f;
        // a climber at the edge is this far to one side
        const float SIDE = 0.6f;

        static Sounds live;

        readonly AudioSource[] own;
        readonly StreamWriter record;
        List<Sound> shown;
        AudioSource ghost;
        Camera main;
        int next;
        int frame;

        // show may be empty, and a ghost from before sounds were kept is silent
        internal Sounds(Transform climber, string show, string to)
        {
            own = climber.GetComponentsInChildren<AudioSource>(true);
            if (show.Length > 0)
            {
                main = Camera.main;
                ghost = new GameObject("ghost sounds").AddComponent<AudioSource>();
                ghost.outputAudioMixerGroup = own[0].outputAudioMixerGroup;
                // the distance that counts is on the screen, not from the game's own listener
                foreach (var source in own.Concat(new[] { ghost }))
                {
                    source.spatialBlend = 0f;
                }
                string file = Path.ChangeExtension(show, ".sounds");
                shown = File.Exists(file) ? Load(file) : new List<Sound>();
            }
            record = new StreamWriter(to) { AutoFlush = true };
            live = this;
        }

        static List<Sound> Load(string file)
        {
            var clips = new Dictionary<string, AudioClip>();
            foreach (var clip in Resources.FindObjectsOfTypeAll<AudioClip>())
            {
                clips[clip.name] = clip;
            }
            return File.ReadAllLines(file).Select(line => line.Split('\t')).Select(part => new Sound {
                Frame = int.Parse(part[0]),
                Clip = clips[part[1]],
                Volume = float.Parse(part[2], CultureInfo.InvariantCulture)
            }).ToList();
        }

        // once a frame, after the camera is in place
        internal void Mix(Vector2 you, Vector2 other)
        {
            foreach (var source in own)
            {
                Place(source, you);
            }
            Place(ghost, other);
            for (; next < shown.Count && shown[next].Frame <= frame; next++)
            {
                ghost.PlayOneShot(shown[next].Clip, shown[next].Volume);
            }
        }

        internal void EndFrame() => frame++;

        void Place(AudioSource source, Vector2 at)
        {
            Vector2 off = (at - (Vector2)main.transform.position) / main.orthographicSize;
            off.x /= main.aspect;
            float far = Mathf.Max(Mathf.Abs(off.x), Mathf.Abs(off.y));
            source.volume = Mathf.Exp(-FADE * far * far);
            source.panStereo = SIDE * Mathf.Clamp(off.x, -1f, 1f);
        }

        internal void Close()
        {
            live = null;
            record.Close();
        }

        [HarmonyPatch(typeof(AudioSource), nameof(AudioSource.PlayOneShot), typeof(AudioClip), typeof(float))]
        static class PlayOneShotPatch
        {
            static void Prefix(AudioSource __instance, AudioClip __0, float __1)
            {
                if (live != null && __0 != null && Array.IndexOf(live.own, __instance) >= 0)
                {
                    live.record.WriteLine(
                        string.Format(CultureInfo.InvariantCulture, "{0}\t{1}\t{2:R}", live.frame, __0.name, __1));
                }
            }
        }
    }
}
