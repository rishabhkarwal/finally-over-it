using System;
using System.IO;
using System.Collections.Generic;
using BepInEx;
using UnityEngine;

namespace GOIRLPlugin
{
    // pace overlay: compare against the expert's time at the nearest point of expert_trace.csv (~1300 points)
    // mid-map spawns offset the agent's clock by the expert's time at the spawn
    // gated on BepInEx/show_rays.txt like the ray overlay
    internal static class SplitsHud
    {
        // dense expert trajectory from expert_trace.csv
        static float[] _ex, _ey, _et;  // px, py, elapsed time
        static int     _n;
        static bool    _loadTried;

        static float _spawnExpertT;   // expert's time at this episode's spawn position
        static float _bestFrac;  // furthest arc reached, so the display only moves forward
        static float _agentExpertT;   // expert time at the agent's current position
        static float _curPy;          // agent's live py, for the readout

        static bool _enabled;
        static int  _recheck;
        static GUIStyle _style, _head;

        static void EnsureLoaded()
        {
            if (_loadTried) return;
            _loadTried = true;
            try
            {
                string p = Path.Combine(Paths.BepInExRootPath, "expert_trace.csv");
                if (!File.Exists(p)) return;
                var xs = new List<float>(1400);
                var ys = new List<float>(1400);
                var ts = new List<float>(1400);
                foreach (var line in File.ReadAllLines(p))
                {
                    if (line.Length == 0 || line[0] == 'p') continue;   // header
                    var c = line.Split(',');
                    if (c.Length < 3) continue;
                    xs.Add(float.Parse(c[0], System.Globalization.CultureInfo.InvariantCulture));
                    ys.Add(float.Parse(c[1], System.Globalization.CultureInfo.InvariantCulture));
                    ts.Add(float.Parse(c[2], System.Globalization.CultureInfo.InvariantCulture));
                }
                _ex = xs.ToArray(); _ey = ys.ToArray(); _et = ts.ToArray();
                _n = _ex.Length;
            }
            catch { _n = 0; }
        }

        // index of the expert point nearest (px, py), or -1 without a trace
        static int NearestIndex(float px, float py)
        {
            if (_n == 0) return -1;
            int best = 0; float bd = float.MaxValue;
            for (int i = 0; i < _n; i++)
            {
                float dx = _ex[i] - px, dy = _ey[i] - py;
                float d = dx * dx + dy * dy;
                if (d < bd) { bd = d; best = i; }
            }
            return best;
        }

        // from DoReset: anchor the expert clock at the spawn, so skipped sections aren't scored as instant
        internal static void OnEpisodeReset(float spawnPx, float spawnPy)
        {
            EnsureLoaded();
            int i = NearestIndex(spawnPx, spawnPy);
            _spawnExpertT = i >= 0 ? _et[i] : 0f;
            _agentExpertT = _spawnExpertT;
            _bestFrac = i >= 0 ? (float)i / Math.Max(1, _n - 1) : 0f;
            _curPy = spawnPy;
        }

        // called each published obs with the live position
        internal static void Sample(float px, float py, float elapsed)
        {
            if (_n == 0) return;
            int i = NearestIndex(px, py);
            if (i < 0) return;
            _agentExpertT = _et[i];
            _curPy = py;
            float frac = (float)i / Math.Max(1, _n - 1);
            if (frac > _bestFrac) _bestFrac = frac;
        }

        static bool WantEnabled()
        {
            if ((_recheck++ % 120) != 0) return _enabled;
            try { _enabled = File.Exists(Path.Combine(Paths.BepInExRootPath, "show_rays.txt")); }
            catch { _enabled = false; }
            return _enabled;
        }

        internal static void Draw()
        {
            if (!WantEnabled()) return;
            EnsureLoaded();

            if (_style == null)
            {
                _style = new GUIStyle { fontSize = 15, richText = true };
                _style.normal.textColor = Color.white;
                _head = new GUIStyle { fontSize = 17, fontStyle = FontStyle.Bold };
                _head.normal.textColor = Color.white;
            }

            const float x = 8f, w = 300f, rowH = 22f;
            float y = 8f;
            float h = rowH * 6 + 12f;
            GUI.Box(new Rect(x - 4f, y - 4f, w + 8f, h), GUIContent.none);

            if (_n == 0)
            {
                GUI.Label(new Rect(x, y, w, rowH), "PACE  (expert_trace.csv missing)", _head);
                return;
            }

            float episodeElapsed = Time.time - GOIRLPlugin.EpisodeStartTime;
            // effective time: the expert's time at the spawn plus this episode's elapsed time
            float agentEffectiveT = _spawnExpertT + episodeElapsed;
            // expert time at the agent's position; a positive delta means behind
            float delta = agentEffectiveT - _agentExpertT;

            GUI.Label(new Rect(x, y, w, rowH), "PACE vs mainmap52 (dense)", _head);
            y += rowH + 4f;

            GUI.Label(new Rect(x, y, w, rowH),
                $"agent py {_curPy,7:0.0}   route {_bestFrac * 100f,5:0.0}%", _style);
            y += rowH;

            GUI.Label(new Rect(x, y, w, rowH),
                $"expert here   t = {_agentExpertT,6:0.0}s", _style);
            y += rowH;

            GUI.Label(new Rect(x, y, w, rowH),
                $"agent eff.    t = {agentEffectiveT,6:0.0}s", _style);
            y += rowH;

            string col = delta <= 0f ? "#5cff5c" : "#ff6b6b";  // ahead green, behind red
            string sign = delta >= 0f ? "+" : "";
            GUI.Label(new Rect(x, y, w, rowH),
                $"<color={col}>{sign}{delta,5:0.0}s  {(delta <= 0f ? "AHEAD" : "behind")}</color>", _head);
        }
    }
}
