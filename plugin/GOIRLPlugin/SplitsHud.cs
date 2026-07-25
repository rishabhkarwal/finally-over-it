using System.IO;
using BepInEx;
using UnityEngine;

namespace GOIRLPlugin
{
    // splits overlay with the ten autosplitter sections (boxes from BarackOBusiness/goi-autosplitter) and live deltas
    // gated on BepInEx/show_rays.txt, so headless instances never run OnGUI
    internal static class SplitsHud
    {
        internal struct Split
        {
            public string Name;
            public float  L, R, B, T;  // autosplitter box: left, right, bottom, top
            public float  ExpertT;      // mainmap52 crossing time (s)
            public float  AgentT;  // agent crossing time this episode (-1 until crossed)
            public Split(string n, float l, float r, float b, float t, float e)
            { Name = n; L = l; R = r; B = b; T = t; ExpertT = e; AgentT = -1f; }
        }

        // (name, left, right, bottom, top, mainmap52 time); the table is not included
        static Split[] _splits = {
        };

        static int  _nextSplit = 0;   // sections cross in order, like the autosplitter
        static bool _enabled;
        static int  _recheck;
        static GUIStyle _style, _head;

        static float _spawnPy;   // where this episode started, for the delta caveat

        // from DoReset: sections below the spawn are marked skipped (AgentT -2), so tracking starts where the agent is
        internal static void OnEpisodeReset(float spawnPy)
        {
            _spawnPy = spawnPy;
            _nextSplit = 0;
            for (int i = 0; i < _splits.Length; i++)
            {
                // the section's top is below the spawn, so it is never climbed
                if (_splits[i].T <= spawnPy) { _splits[i].AgentT = -2f; _nextSplit = i + 1; }
                else                          _splits[i].AgentT = -1f;
            }
        }

        // advance past every section the agent is already above, since narrow boxes can be skipped in one frame
        internal static void Sample(float px, float py, float elapsed)
        {
            while (_nextSplit < _splits.Length)
            {
                var s = _splits[_nextSplit];
                bool inBox   = px >= s.L && px <= s.R && py >= s.B && py <= s.T;
                bool climbedPast = py > s.T;   // already above this section
                if (inBox || climbedPast)
                {
                    _splits[_nextSplit].AgentT = elapsed;
                    _nextSplit++;
                    continue;  // several narrow boxes may clear in one jump
                }
                break;
            }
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

            if (_style == null)
            {
                _style = new GUIStyle { fontSize = 14, richText = true };
                _style.normal.textColor = Color.white;
                _head = new GUIStyle { fontSize = 16, fontStyle = FontStyle.Bold };
                _head.normal.textColor = Color.white;
            }

            float elapsed = Time.time - GOIRLPlugin.EpisodeStartTime;
            const float x = 8f, w = 250f, rowH = 20f;
            float y = 8f;
            float h = rowH * (_splits.Length + 2) + 12f;
            GUI.Box(new Rect(x - 4f, y - 4f, w + 8f, h), GUIContent.none);

            GUI.Label(new Rect(x, y, w, rowH),
                $"SPLITS   t={elapsed,6:0.0}s  vs mainmap52", _head);
            y += rowH + 4f;

            // the delta only means something for a run from the bottom, so mid-map spawns show times alone
            bool fromStart = _splits.Length == 0 || _splits[0].AgentT != -2f;

            for (int i = 0; i < _splits.Length; i++)
            {
                var s = _splits[i];
                string cell;
                if (s.AgentT == -2f)
                {
                    cell = "<color=#555555>— skipped (spawned above)</color>";
                }
                else if (s.AgentT >= 0f && fromStart)
                {
                    float d = s.AgentT - s.ExpertT;
                    string col = d <= 0f ? "#5cff5c" : "#ff6b6b";  // ahead green, behind red
                    cell = $"<color={col}>{(d>=0?"+":"")}{d,5:0.0}s</color>  ({s.AgentT,5:0.0})";
                }
                else if (s.AgentT >= 0f)
                {
                    cell = $"<color=#9cd0ff>reached {s.AgentT,5:0.0}s</color>";  // no delta (mid-map)
                }
                else if (i == _nextSplit && fromStart)
                {
                    float behind = elapsed - s.ExpertT;
                    string col = behind <= 0f ? "#aaaaaa" : "#ff6b6b";
                    cell = $"<color={col}>-- live ({(behind>=0?"+":"")}{behind,4:0.0}s)</color>";
                }
                else if (i == _nextSplit)
                {
                    cell = "<color=#aaaaaa>-- live (target)</color>";   // mid-map: no comparable delta
                }
                else
                {
                    cell = $"<color=#666666>expert {s.ExpertT,5:0.0}s</color>";
                }
                GUI.Label(new Rect(x, y, w, rowH), $"{s.Name,-9} {cell}", _style);
                y += rowH;
            }
        }
    }
}
