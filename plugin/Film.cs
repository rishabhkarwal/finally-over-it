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
        GUIStyle style;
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
                Name(main, yours, You, "This climb: finished", new Color(1f, 1f, 1f, seen));
                Name(main, theirs, Ghost, "WR", new Color(0.5f, 0.8f, 1f, seen));
            }
        }

        void Name(Camera main, Glass glass, Vector2 pot, string text, Color colour)
        {
            float line = Screen.height / 36f;
            style = style ?? Hud.Text(26f, true, TextAnchor.MiddleLeft);
            Vector3 at = main.WorldToScreenPoint(pot);
            var box = new Rect(at.x + line, Screen.height - at.y - 0.75f * line, 12f * line, 1.5f * line);
            // a dot marks the climber, who is a few pixels high here
            var dot = new Rect(at.x - line / 6f, Screen.height - at.y - line / 6f, line / 3f, line / 3f);
            float wide = style.CalcSize(new GUIContent(text)).x + line;
            glass.Draw(new Rect(box.x - line / 2f, box.y, wide, box.height), box.height / 2f, colour.a);
            GUI.color = colour;
            GUI.DrawTexture(dot, Texture2D.whiteTexture);
            GUI.Label(box, text, style);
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
