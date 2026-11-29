using System.Collections;
using System.IO;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace AngryGroupmates
{
    /// <summary>
    /// One-shot editor screenshot helper shared by the P0 gallery and P1 scene
    /// previews. The editor menu arms a SessionState flag and enters Play mode;
    /// this component then renders the Main Camera into a RenderTexture, writes
    /// a PNG and leaves Play mode again.
    /// </summary>
    public sealed class GalleryCapture : MonoBehaviour
    {
        // Set by the scene builders so each scene writes its own preview file.
        public string captureFileName = "gallery.png";
        public int captureWidth = 1920;
        public int captureHeight = 1080;

        // P2 previews wait briefly so the pose driver can move the character
        // away from its import T-pose before the frame is written.
        public float captureDelay = 0f;

        private IEnumerator Start()
        {
#if UNITY_EDITOR
            const string flag = "AngryGroupmates.CaptureGallery";
            if (!SessionState.GetBool(flag, false)) yield break;
            SessionState.SetBool(flag, false);

            // Let the scene finish loading and the first frame settle.
            yield return new WaitForEndOfFrame();
            yield return new WaitForEndOfFrame();

            // Animated previews need a moment of motion before capturing.
            if (captureDelay > 0f) yield return new WaitForSecondsRealtime(captureDelay);

            Camera camera = Camera.main;
            if (camera == null)
            {
                Debug.LogError("[AngryGroupmates] Screenshot failed: no MainCamera tagged camera.");
                EditorApplication.ExitPlaymode();
                yield break;
            }

            string fileName = string.IsNullOrEmpty(captureFileName) ? "capture.png" : captureFileName;
            string folder = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Screenshots"));
            Directory.CreateDirectory(folder);
            string path = Path.Combine(folder, fileName);

            // Render through a dedicated RenderTexture. Reading the Game view can
            // return an uninitialized cyan target when the editor window is not
            // focused; a camera target texture is deterministic.
            RenderTexture target = new RenderTexture(captureWidth, captureHeight, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            RenderTexture previousTarget = camera.targetTexture;
            camera.targetTexture = target;

            // The render pipeline draws the camera into the target during the
            // normal frame loop, so wait for two frames instead of calling
            // Camera.Render (which is unreliable under URP).
            yield return new WaitForEndOfFrame();
            yield return new WaitForEndOfFrame();

            RenderTexture previousActive = RenderTexture.active;
            RenderTexture.active = target;
            Texture2D texture = new Texture2D(captureWidth, captureHeight, TextureFormat.RGB24, false);
            texture.ReadPixels(new Rect(0f, 0f, captureWidth, captureHeight), 0, 0);
            texture.Apply();
            RenderTexture.active = previousActive;
            camera.targetTexture = previousTarget;

            File.WriteAllBytes(path, texture.EncodeToPNG());
            Destroy(texture);
            target.Release();
            Destroy(target);
            Debug.Log($"[AngryGroupmates] Screenshot saved: {path}");

            yield return new WaitForSecondsRealtime(0.25f);
            EditorApplication.ExitPlaymode();
#else
            yield break;
#endif
        }
    }
}
