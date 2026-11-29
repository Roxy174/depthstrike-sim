using UnityEngine;
using UnityEngine.Rendering;

namespace AngryGroupmates
{
    /// <summary>
    /// One short-lived explosion quad. Spawned at the event position, it always
    /// faces the camera, expands and fades over ~0.25 s, then destroys itself.
    /// This is pure presentation: it never influences whether a hit happened.
    /// </summary>
    public sealed class ExplosionBillboardFx : MonoBehaviour
    {
        // Default lifetime from the art guide's hit timeline.
        private const float DefaultDuration = 0.25f;

        private Renderer quadRenderer;
        private Camera viewCamera;
        private MaterialPropertyBlock colorBlock;
        private float age;
        private float duration;

        /// <summary>
        /// Creates the quad in world space. A null material is treated as a
        /// configuration error and produces nothing.
        /// </summary>
        public static void Spawn(Material material, Vector3 position, Camera camera, float duration = DefaultDuration)
        {
            if (material == null)
            {
                Debug.LogWarning("[AngryGroupmates] Explosion material is not assigned; skipping explosion FX.");
                return;
            }

            GameObject quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
            quad.name = "Explosion FX";
            quad.transform.position = position;

            // The quad is a billboard only; a collider would violate the
            // "Unity never judges" rule and is not needed.
            Collider collider = quad.GetComponent<Collider>();
            if (collider != null) Destroy(collider);

            ExplosionBillboardFx fx = quad.AddComponent<ExplosionBillboardFx>();
            fx.Initialize(material, camera, duration);
        }

        /// <summary>Assigns the shared material and captures per-instance state.</summary>
        private void Initialize(Material material, Camera camera, float duration)
        {
            this.duration = Mathf.Max(0.01f, duration);
            viewCamera = camera;
            age = 0f;

            quadRenderer = GetComponent<Renderer>();
            quadRenderer.sharedMaterial = material;
            quadRenderer.shadowCastingMode = ShadowCastingMode.Off;
            quadRenderer.receiveShadows = false;

            // Per-instance alpha without cloning the shared material.
            colorBlock = new MaterialPropertyBlock();
            colorBlock.SetColor("_BaseColor", Color.white);
            quadRenderer.SetPropertyBlock(colorBlock);

            transform.localScale = Vector3.one * 0.5f;
        }

        private void LateUpdate()
        {
            // Scaled time keeps the flash frozen during the hitstop, which reads
            // as a deliberate impact freeze rather than a skipped animation.
            age += Time.deltaTime;
            float t = Mathf.Clamp01(age / duration);

            // Expand quickly at first, then settle; alpha fades out.
            transform.localScale = Vector3.one * Mathf.Lerp(0.5f, 1.9f, Mathf.Sqrt(t));
            if (viewCamera != null)
            {
                transform.rotation = viewCamera.transform.rotation;
            }

            colorBlock.SetColor("_BaseColor", new Color(1f, 1f, 1f, 1f - t * t));
            quadRenderer.SetPropertyBlock(colorBlock);

            if (age >= duration)
            {
                Destroy(gameObject);
            }
        }
    }
}
