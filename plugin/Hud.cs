using System.Collections.Generic;
using System.Globalization;
using UnityEngine;

namespace Goi
{
    // Splits of the run in progress beside those of reference runs. The client sends the table as tab-separated text:
    // a header (split, x min, x max, y min, y max, the references' names) and a row per split, in seconds, below 0 if unknown.
    // The pot passes a split inside its box, as in the community's LiveSplit script, and the last when the credits start.
    // A name starting with "-" is a part of the split below it, shown while that split is next and after the credits.
    // A run may miss a box: the next one it enters is passed, and the missed ones stay without a time.
    sealed class Hud : MonoBehaviour
    {
        const int ROW = 32, NAME = 156, TIME = 74, EDGE = 26, PAD = 24, HEAD = 74;
        // the sizes here suit a screen this many pixels high; a taller one gets larger text
        const float HEIGHT = 1000f;

        string[] references;
        string[] names;
        float[][] zones;
        float[][] times;
        float[] passed;
        int next;
        float clock;
        bool ended;
        GUIStyle left, right, strong, small, big, lead;
        readonly Glass glass = new Glass();
        static readonly Color Ahead = new Color(0.49f, 1f, 0.66f), Slower = new Color(1f, 0.6f, 0.55f);

        // the colour of the record's climber
        internal static readonly Color Record = new Color(0.5f, 0.8f, 1f);

        // for the film: when this run ended, and how much longer the first reference took
        internal string Finish => Seconds(passed[passed.Length - 1]);
        internal string Behind => Seconds(times[times.Length - 1][0] - passed[passed.Length - 1]);

        internal void Begin(string table)
        {
            string[] lines = table.Trim().Split('\n');
            string[] header = lines[0].Split('\t');
            references = new string[header.Length - 5];
            System.Array.Copy(header, 5, references, 0, references.Length);
            int n = lines.Length - 1;
            names = new string[n];
            zones = new float[n][];
            times = new float[n][];
            passed = new float[n];
            next = 0;
            for (int i = 0; i < n; i++)
            {
                string[] cells = lines[i + 1].Split('\t');
                var numbers = new float[cells.Length - 1];
                for (int k = 0; k < numbers.Length; k++)
                {
                    numbers[k] = float.Parse(cells[k + 1], CultureInfo.InvariantCulture);
                }
                names[i] = cells[0];
                passed[i] = -1f;
                zones[i] = new[] { numbers[0], numbers[1], numbers[2], numbers[3] };
                times[i] = new float[references.Length];
                System.Array.Copy(numbers, 4, times[i], 0, references.Length);
            }
        }

        // once per physics step, with the pot as that step left it and the game's own play time, which leaderboard times use
        internal void Step(Vector2 pot, float played)
        {
            if (ended)
            {
                // a film goes on to the record's finish, and so does its clock
                if (names != null && GetComponent<Film>() != null)
                {
                    clock = Mathf.Max(clock, Mathf.Min(clock + Time.fixedDeltaTime, times[names.Length - 1][0]));
                }
                return;
            }
            clock = played;
            // only the credits turn gravity upwards, and a run ends when they start
            ended = Physics2D.gravity.y > 0f;
            if (ended)
            {
                Debug.Log("credits at game time " + played.ToString("0.0000", CultureInfo.InvariantCulture));
            }
            if (names == null)
            {
                return;
            }
            bool whole = false;
            for (int i = next; i < names.Length; i++)
            {
                float[] z = zones[i];
                bool part = names[i][0] == '-';
                // a part can't pass while an official split before it is still open, or it would hide that split
                if (part && whole)
                {
                    continue;
                }
                whole |= !part;
                if (i == names.Length - 1 ? ended : pot.x > z[0] && pot.x < z[1] && pot.y > z[2] && pot.y < z[3])
                {
                    passed[i] = played;
                    next = i + 1;
                    break;
                }
            }
        }

        void OnGUI()
        {
            if (names == null)
            {
                return;
            }
            if (left == null)
            {
                left = Text(16, false, TextAnchor.MiddleLeft);
                right = Text(16, false, TextAnchor.MiddleRight);
                strong = Text(16, true, TextAnchor.MiddleRight);
                small = Text(12, false, TextAnchor.MiddleRight);
                big = Text(46, true, TextAnchor.MiddleLeft);
                lead = Text(20, true, TextAnchor.MiddleRight);
            }
            int width = NAME + TIME * (1 + references.Length);
            var shown = new List<int>();
            for (int i = 0; i < names.Length; i++)
            {
                if (names[i][0] != '-' || ended || Split(i) == Split(next))
                {
                    shown.Add(i);
                }
            }
            // the top right corner, since a climber seldom goes there
            float x = Screen.width / Scale - EDGE - width - PAD;
            glass.Draw(Scaled(x - PAD, EDGE, width + 2 * PAD, HEAD + ROW * shown.Count + PAD / 2), 30f * Scale, 1f);
            GUI.color = ended && clock > passed[names.Length - 1] ? Record : Color.white;
            GUI.Label(Scaled(x, EDGE + 14, NAME, HEAD - 26), Seconds(clock), big);
            int last = System.Array.FindLastIndex(passed, t => t >= 0f);
            for (int r = 0; r < references.Length; r++)
            {
                GUI.color = new Color(1f, 1f, 1f, 0.75f);
                GUI.Label(Scaled(x + NAME + (r + 1) * TIME, EDGE + 18, TIME, 16), references[r], small);
                if (last >= 0 && times[last][r] >= 0f)
                {
                    float gap = passed[last] - times[last][r];
                    GUI.color = gap <= 0f ? Ahead : Slower;
                    GUI.Label(Scaled(x + NAME + (r + 1) * TIME, EDGE + 36, TIME, 24), Gap(gap), lead);
                }
            }
            for (int row = 1; row <= shown.Count; row++)
            {
                int i = shown[row - 1];
                bool done = passed[i] >= 0f;
                var plain = new Color(1f, 1f, 1f, done || i == next ? 1f : 0.7f);
                if (i == next && !ended)
                {
                    float y = EDGE + HEAD + (row - 1) * ROW;
                    GUI.color = Color.white;
                    Glass.Round(Scaled(x - PAD / 2, y, width + PAD, ROW), Texture2D.whiteTexture,
                        new Color(1f, 1f, 1f, 0.21f), 0f, 10f * Scale);
                }
                Cell(x, row, 0, left, names[i].Replace("-", "    at "), plain);
                Cell(x, row, 1, right, done ? Seconds(passed[i]) : "", plain);
                for (int r = 0; r < references.Length; r++)
                {
                    float t = times[i][r], gap = passed[i] - t;
                    string text = t < 0f ? "-" : done ? Gap(gap) : Seconds(t);
                    Cell(x, row, r + 2, done ? strong : right, text,
                        !done || t < 0f ? plain : gap <= 0f ? Ahead : Slower);
                }
            }
        }

        // the official split that row i is, or is a part of
        int Split(int i)
        {
            while (i < names.Length - 1 && names[i][0] == '-')
            {
                i++;
            }
            return i;
        }

        void Cell(float x, int row, int column, GUIStyle style, string text, Color colour)
        {
            GUI.color = colour;
            float y = EDGE + HEAD + (row - 1) * ROW;
            var at = column == 0 ? Scaled(x, y, NAME, ROW) : Scaled(x + NAME + (column - 1) * TIME, y, TIME, ROW);
            GUI.Label(at, text, style);
        }

        // text of the overlays, in fonts from tools/fonts.py if they are installed
        internal static GUIStyle Text(float size, bool strong, TextAnchor anchor) => new GUIStyle(GUI.skin.label)
        {
            font = Font.CreateDynamicFontFromOSFont(
                    new[] { strong ? "Climb Semibold" : "Climb Text", "Helvetica Neue" }, 16),
            fontSize = Mathf.RoundToInt(size * Scale), alignment = anchor, wordWrap = false, richText = true,
            padding = new RectOffset(), clipping = TextClipping.Overflow
        };

        internal static float Scale => Mathf.Max(1f, Screen.height / HEIGHT);

        static Rect Scaled(float x, float y, float width, float height) =>
            new Rect(x * Scale, y * Scale, width * Scale, height * Scale);

        // a true minus sign, as wide as the plus
        static string Gap(float t) => t.ToString("+0.00;\u22120.00", CultureInfo.InvariantCulture);

        static string Seconds(float t) => t.ToString("0.00", CultureInfo.InvariantCulture);
    }
}
