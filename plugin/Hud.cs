using System.Globalization;
using UnityEngine;

namespace Goi
{
    // Splits of the run in progress beside those of reference runs. The table comes from the client as tab-separated text:
    // a header (split, x min, x max, y min, then the references' names) and one row per split, times in seconds, below 0 if unknown.
    // A split is passed when the pot is inside its x range and at or above its height, in the table's order; the last one when the credits start.
    sealed class Hud : MonoBehaviour
    {
        const int ROW = 24, NAME = 150, TIME = 80;

        string[] references;
        string[] names;
        float[][] zones;
        float[][] times;
        float[] passed;
        int next;
        float clock;
        bool ended;
        GUIStyle left;
        GUIStyle right;

        internal void Begin(string table)
        {
            string[] lines = table.Trim().Split('\n');
            string[] header = lines[0].Split('\t');
            references = new string[header.Length - 4];
            System.Array.Copy(header, 4, references, 0, references.Length);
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
                zones[i] = new[] { numbers[0], numbers[1], numbers[2] };
                times[i] = new float[references.Length];
                System.Array.Copy(numbers, 3, times[i], 0, references.Length);
            }
        }

        // once per physics step, with the pot as that step left it and the game's own play time, which leaderboard times use
        internal void Step(Vector2 pot, float played)
        {
            if (ended)
            {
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
            while (next < names.Length && (next == names.Length - 1 ? ended : pot.x >= zones[next][0] && pot.x <= zones[next][1] && pot.y >= zones[next][2]))
            {
                passed[next++] = played;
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
                left = new GUIStyle(GUI.skin.label) { fontSize = 16, wordWrap = false };
                right = new GUIStyle(left) { alignment = TextAnchor.UpperRight };
            }
            int width = NAME + TIME * (1 + references.Length);
            GUI.color = new Color(0f, 0f, 0f, 0.7f);
            GUI.DrawTexture(new Rect(8, 8, width + 16, ROW * (names.Length + 1) + 8), Texture2D.whiteTexture);
            Cell(0, 0, Seconds(clock), Color.white);
            for (int r = 0; r < references.Length; r++)
            {
                Cell(0, r + 2, references[r], Color.white);
            }
            for (int i = 0; i < names.Length; i++)
            {
                bool done = i < next;
                Color plain = done ? Color.white : Color.grey;
                Cell(i + 1, 0, names[i], plain);
                Cell(i + 1, 1, done ? Seconds(passed[i]) : "", plain);
                for (int r = 0; r < references.Length; r++)
                {
                    float t = times[i][r], gap = passed[i] - t;
                    string text = t < 0f ? "-" : done ? gap.ToString("+0.00;-0.00", CultureInfo.InvariantCulture) : Seconds(t);
                    Cell(i + 1, r + 2, text, !done || t < 0f ? plain : gap <= 0f ? Color.green : new Color(1f, 0.45f, 0.4f));
                }
            }
        }

        void Cell(int row, int column, string text, Color colour)
        {
            GUI.color = colour;
            var at = column == 0 ? new Rect(16, 12 + row * ROW, NAME, ROW) : new Rect(16 + NAME + (column - 1) * TIME, 12 + row * ROW, TIME, ROW);
            GUI.Label(at, text, column == 0 ? left : right);
        }

        static string Seconds(float t) => t.ToString("0.00", CultureInfo.InvariantCulture);
    }
}
