using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// The "+10" popup spawned at a hit point. It floats upward and fades over
    /// 0.6 s. The number comes straight from the Python event; Unity never adds
    /// or recalculates score itself.
    /// </summary>
    public sealed class FloatingScoreFx : MonoBehaviour
    {
        // Duration from the art guide's hit timeline.
        private const float DefaultDuration = 0.6f;

        private TextMesh mesh;
        private Camera viewCamera;
        private Vector3 startPosition;
        private Color baseColor;
        private float age;
        private float duration;

        /// <summary>Creates a floating label in world space.</summary>
        public static void Spawn(string text, Vector3 position, Color color, Camera camera, float duration = DefaultDuration)
        {
            GameObject popup = new GameObject("Score Popup");
            popup.transform.position = position;

            TextMesh textMesh = popup.AddComponent<TextMesh>();
            textMesh.text = text;
            textMesh.fontSize = 64;
            textMesh.characterSize = 0.06f;
            textMesh.anchor = TextAnchor.MiddleCenter;
            textMesh.alignment = TextAlignment.Center;
            textMesh.color = color;

            // Unity 6 ships the legacy runtime font under this name. If it is
            // missing, fall back to a system font so the popup still appears.
            Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (font == null) font = Font.CreateDynamicFontFromOSFont("Arial", 64);
            if (font != null) textMesh.font = font;

            FloatingScoreFx fx = popup.AddComponent<FloatingScoreFx>();
            fx.Initialize(textMesh, color, camera, duration);
        }

        private void Initialize(TextMesh textMesh, Color color, Camera camera, float duration)
        {
            mesh = textMesh;
            baseColor = color;
            viewCamera = camera;
            this.duration = Mathf.Max(0.01f, duration);
            startPosition = transform.position;
            age = 0f;
        }

        private void LateUpdate()
        {
            // Unscaled time keeps the popup readable during the 70 ms hitstop.
            age += Time.unscaledDeltaTime;
            float t = Mathf.Clamp01(age / duration);

            // Rise about one metre, easing out, and fade in the last half.
            float rise = 1f - (1f - t) * (1f - t);
            transform.position = startPosition + Vector3.up * (1f * rise);

            if (viewCamera != null)
            {
                transform.rotation = viewCamera.transform.rotation;
            }

            mesh.color = new Color(baseColor.r, baseColor.g, baseColor.b, 1f - t);

            if (age >= duration)
            {
                Destroy(gameObject);
            }
        }
    }
}
