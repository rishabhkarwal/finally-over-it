using System;
using System.Collections;
using System.IO;
using System.Net.Sockets;
using UnityEngine;

namespace Goi
{
    // Films a run for tools/play: the camera follows a path from tools/film.py, and every second frame goes to a local
    // port as raw RGB, bottom row first. The game waits for each one, so the film is smooth at any size.
    sealed class Film : MonoBehaviour
    {
        const int EVERY = 2, FLOATS = 3;
        // wider than this half height, the climbers are specks and get names
        const float NAMED = 20f;

        internal Vector2 You, Ghost;

        float[] path;
        int frame = -1;
        NetworkStream to;
        Texture2D picture;
        GUIStyle bold, plain;
        readonly Glass yours = new Glass(), theirs = new Glass();

        // null unless GOI_FILM names a camera path and GOI_FILM_PORT the port
        internal static Film Begin(GameObject host)
        {
            string file = Environment.GetEnvironmentVariable("GOI_FILM");
            if (string.IsNullOrEmpty(file))
            {
                return null;
            }
            string size = Screen.width + "x" + Screen.height;
            if (size != Environment.GetEnvironmentVariable("GOI_FILM_SIZE"))
            {
                throw new InvalidOperationException("the game draws " + size + ", not GOI_FILM_SIZE");
            }
            var film = host.AddComponent<Film>();
            byte[] bytes = File.ReadAllBytes(file);
            film.path = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, film.path, 0, bytes.Length);
            int port = int.Parse(Environment.GetEnvironmentVariable("GOI_FILM_PORT"));
            film.to = new TcpClient("127.0.0.1", port).GetStream();
            film.picture = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
            // the film has no sound, and nobody needs to hear it being made
            AudioListener.volume = 0f;
            film.StartCoroutine(film.Shoot());
            Debug.Log("filming at " + size + ", quality " + QualitySettings.GetQualityLevel() +
                      ", antialiasing " + QualitySettings.antiAliasing);
            return film;
        }

        // the middle of the view, and half its height in z; the last one holds
        internal Vector3 Next()
        {
            frame++;
            int i = Mathf.Min(frame * FLOATS, path.Length - FLOATS);
            return new Vector3(path[i], path[i + 1], path[i + 2]);
        }

        internal void Label(Camera main)
        {
            // names fade in as the view widens
            float seen = Mathf.Clamp01(main.orthographicSize / NAMED - 1f);
            if (seen > 0f)
            {
                var hud = GetComponent<Hud>();
                Name(main, yours, You, "AI", "Finished in " + hud.Finish, Color.white, seen);
                Name(main, theirs, Ghost, "WR", hud.Behind + " s behind", Hud.Record, seen);
            }
        }

        void Name(Camera main, Glass glass, Vector2 pot, string name, string result, Color colour, float seen)
        {
            float line = Screen.height / 36f;
            bold = bold ?? Hud.Text(26f, true, TextAnchor.MiddleLeft);
            plain = plain ?? Hud.Text(19f, false, TextAnchor.MiddleLeft);
            colour.a = seen;
            Vector3 at = main.WorldToScreenPoint(pot);
            float y = Screen.height - at.y;
            float wide = plain.CalcSize(new GUIContent(result)).x;
            glass.Draw(new Rect(at.x + 0.7f * line, y - 1.25f * line, wide + 1.5f * line, 2.5f * line), 0.65f * line,
                seen);
            // a dot marks the climber, who is a few pixels high here
            float dot = line / 5f;
            Glass.Round(new Rect(at.x - dot, y - dot, 2f * dot, 2f * dot), Texture2D.whiteTexture, colour, 0f, dot);
            // the font sits low in its line
            var box = new Rect(at.x + 1.45f * line, y - 1.15f * line - 0.17f * bold.fontSize, wide, 1.3f * line);
            GUI.color = colour;
            GUI.Label(box, name, bold);
            box.y = y + 0.05f * line - 0.17f * plain.fontSize;
            box.height = line;
            GUI.color = new Color(0.8f, 0.82f, 0.86f, seen);
            GUI.Label(box, result, plain);
        }

        IEnumerator Shoot()
        {
            var drawn = new WaitForEndOfFrame();
            while (frame * FLOATS < path.Length)
            {
                yield return drawn;
                if (frame >= 0 && frame % EVERY == 0)
                {
                    picture.ReadPixels(new Rect(0, 0, picture.width, picture.height), 0, 0, false);
                    byte[] pixels = picture.GetRawTextureData();
                    to.Write(pixels, 0, picture.width * picture.height * 3);
                }
            }
            to.Close();
        }
    }
}
