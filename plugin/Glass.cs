using UnityEngine;

namespace Goi
{
    // A pane of frosted glass for the overlays: the game behind it, blurred and tinted, with a bright rim and a shadow.
    sealed class Glass
    {
        // sizes in pixels of a screen Hud.HEIGHT high: one blurred square, and how far the shadow spreads
        const float SQUARE = 8f, SHADOW = 30f;
        // the blur's width and reach, in squares
        const float BLUR = 1.75f;
        const int REACH = 4;
        const float SATURATION = 1.7f, BRIGHTNESS = 0.6f;
        const int LAYERS = 10;

        static Texture2D rim;
        static float[] weights;

        Texture2D behind;
        Texture2D pane;
        int drawn;

        // only while the GUI repaints, since it reads the picture drawn so far
        internal void Draw(Rect at, float radius, float seen)
        {
            if (Event.current.type != EventType.Repaint)
            {
                return;
            }
            if (rim == null)
            {
                Prepare();
            }
            // reading the screen is slow, and nobody sees a blur that is one frame old
            if (pane == null || drawn++ % 2 == 0)
            {
                Blur(at);
            }
            GUI.color = Color.white;
            for (int i = 1; i <= LAYERS; i++)
            {
                float spread = SHADOW * Hud.Scale * i / LAYERS;
                var under = new Rect(at.x - spread, at.y - spread + 10f * Hud.Scale, at.width + 2f * spread,
                    at.height + 2f * spread);
                Round(under, Texture2D.whiteTexture, new Color(0f, 0f, 0f, 0.035f * seen), 0f, radius + spread);
            }
            Round(at, pane, new Color(1f, 1f, 1f, seen), 0f, radius);
            Round(at, rim, new Color(1f, 1f, 1f, seen), Mathf.Max(1f, 1.2f * Hud.Scale), radius);
        }

        internal static void Round(Rect at, Texture image, Color colour, float border, float radius) =>
            GUI.DrawTexture(at, image, ScaleMode.StretchToFill, true, 0f, colour, border, radius);

        static void Prepare()
        {
            weights = new float[2 * REACH + 1];
            float total = 0f;
            for (int k = 0; k < weights.Length; k++)
            {
                total += weights[k] = Mathf.Exp(-0.5f * (k - REACH) * (k - REACH) / (BLUR * BLUR));
            }
            for (int k = 0; k < weights.Length; k++)
            {
                weights[k] /= total;
            }
            // light falls on the glass from above
            rim = new Texture2D(1, 32, TextureFormat.ARGB32, false) { wrapMode = TextureWrapMode.Clamp };
            for (int i = 0; i < 32; i++)
            {
                rim.SetPixel(0, i, new Color(1f, 1f, 1f, 0.22f + 0.5f * Mathf.Pow(i / 31f, 6f)));
            }
            rim.Apply();
        }

        void Blur(Rect at)
        {
            float square = SQUARE * Hud.Scale;
            int columns = Mathf.Max(1, Mathf.RoundToInt(at.width / square));
            int rows = Mathf.Max(1, Mathf.RoundToInt(at.height / square));
            if (pane == null || pane.width != columns || pane.height != rows)
            {
                Object.Destroy(pane);
                pane = new Texture2D(columns, rows, TextureFormat.RGB24, false) { wrapMode = TextureWrapMode.Clamp };
            }
            float margin = REACH * square;
            int x0 = Mathf.Clamp(Mathf.FloorToInt(at.x - margin), 0, Screen.width - 1);
            int x1 = Mathf.Clamp(Mathf.CeilToInt(at.xMax + margin), x0 + 1, Screen.width);
            // the screen is read from the bottom up
            float bottom = Screen.height - at.yMax;
            int y0 = Mathf.Clamp(Mathf.FloorToInt(bottom - margin), 0, Screen.height - 1);
            int y1 = Mathf.Clamp(Mathf.CeilToInt(bottom + at.height + margin), y0 + 1, Screen.height);
            int width = x1 - x0, height = y1 - y0;
            if (behind == null || behind.width != width || behind.height != height)
            {
                Object.Destroy(behind);
                behind = new Texture2D(width, height, TextureFormat.RGB24, false);
            }
            behind.ReadPixels(new Rect(x0, y0, width, height), 0, 0, false);
            byte[] seen = behind.GetRawTextureData();

            int wide = columns + 2 * REACH, high = rows + 2 * REACH;
            var squares = new Vector3[wide * high];
            float w = at.width / columns, h = at.height / rows;
            int step = Mathf.Max(1, Mathf.RoundToInt(Hud.Scale));
            for (int r = 0; r < high; r++)
            {
                for (int c = 0; c < wide; c++)
                {
                    int left = Mathf.RoundToInt(at.x + (c - REACH) * w) - x0;
                    int low = Mathf.RoundToInt(bottom + (r - REACH) * h) - y0;
                    Vector3 sum = Vector3.zero;
                    int count = 0;
                    for (int y = 0; y < h; y += step)
                    {
                        int line = Mathf.Clamp(low + y, 0, height - 1) * width;
                        for (int x = 0; x < w; x += step)
                        {
                            int i = 3 * (line + Mathf.Clamp(left + x, 0, width - 1));
                            sum.x += seen[i];
                            sum.y += seen[i + 1];
                            sum.z += seen[i + 2];
                            count++;
                        }
                    }
                    squares[r * wide + c] = sum / (255f * count);
                }
            }
            var across = new Vector3[columns * high];
            for (int r = 0; r < high; r++)
            {
                for (int c = 0; c < columns; c++)
                {
                    for (int k = 0; k < weights.Length; k++)
                    {
                        across[r * columns + c] += weights[k] * squares[r * wide + c + k];
                    }
                }
            }
            var colours = new Color[columns * rows];
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < columns; c++)
                {
                    Vector3 sum = Vector3.zero;
                    for (int k = 0; k < weights.Length; k++)
                    {
                        sum += weights[k] * across[(r + k) * columns + c];
                    }
                    float grey = 0.21f * sum.x + 0.72f * sum.y + 0.07f * sum.z;
                    var flat = new Vector3(grey, grey, grey);
                    sum = Vector3.Max(Vector3.zero, flat + SATURATION * (sum - flat));
                    // a sheen from the top left, faint in the middle, and a glow along the bottom
                    float down = 1f - (r + 0.5f) / rows, along = 0.8f * down + 0.2f * (c + 0.5f) / columns;
                    float sheen = along < 0.45f
                        ? Mathf.Lerp(0.2f, 0.07f, along / 0.45f)
                        : Mathf.Lerp(0.07f, 0.12f, (along - 0.45f) / 0.55f);
                    sum = Vector3.Lerp(BRIGHTNESS * sum, Vector3.one, sheen + 0.06f * Mathf.Clamp01(1f - r / 3f));
                    colours[r * columns + c] = new Color(sum.x, sum.y, sum.z);
                }
            }
            pane.SetPixels(colours);
            pane.Apply();
        }
    }
}
