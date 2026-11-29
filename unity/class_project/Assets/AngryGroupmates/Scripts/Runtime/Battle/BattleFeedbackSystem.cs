using System.Collections;
using UnityEngine;
using UnityEngine.UI;

namespace AngryGroupmates
{
    /// <summary>
    /// Turns Python gameplay events into the presentation timeline from the art
    /// guide. It consumes events only; it never decides that a hit happened.
    ///
    /// hit      : explosion -> feathers -> score popup -> 70 ms hitstop -> shake
    /// miss     : red screen flash only (no hitstop, no shake)
    /// bomb_hit : white flash -> explosion -> slow motion -> heavy shake
    /// </summary>
    public sealed class BattleFeedbackSystem : MonoBehaviour
    {
        [Tooltip("Camera that is shaken and faced by billboards. Defaults to Camera.main.")]
        public Camera targetCamera;
        public bool TrackingCameraActive { get; set; }

        [Tooltip("Transparent unlit material using the explosion texture.")]
        public Material explosionMaterial;

        [Tooltip("Wire kind -> feather prefab. Unknown kinds fall back to the first entry.")]
        public KindPrefab[] featherPrefabs;

        [Tooltip("Optional audio director on the same hero. Assigned by the P6 builder.")]
        public AudioDirector audioDirector;

        [Tooltip("Color of the +score popup.")]
        public Color scoreColor = new Color(1f, 0.86f, 0.22f);

        [Tooltip("Full-screen tint for a missed bird.")]
        public Color missFlashColor = new Color(0.85f, 0.08f, 0.08f, 0.35f);

        [Tooltip("Full-screen tint when TNT is hit.")]
        public Color bombFlashColor = new Color(1f, 1f, 1f, 0.9f);

        [Header("Hit timing")]
        [Tooltip("Delay before the impact freeze, per the art guide (60-90 ms).")]
        public float hitStopDelay = 0.06f;

        [Tooltip("How long the freeze lasts, measured in real seconds.")]
        public float hitStopDuration = 0.07f;

        [Tooltip("Camera shake amplitude in metres.")]
        public float shakeAmplitude = 0.08f;

        [Tooltip("Camera shake decay in seconds.")]
        public float shakeDuration = 0.25f;

        [Header("Bomb timing")]
        [Tooltip("Time scale applied during the bomb slow motion.")]
        public float bombSlowMotionScale = 0.25f;

        [Tooltip("Real-time length of the bomb slow motion.")]
        public float bombSlowMotionDuration = 0.6f;

        // Source and projectile lookup live on the same hero GameObject.
        private ISnapshotSource source;
        private ProjectileViewSystem projectiles;

        // Full-screen flash overlay, created at runtime so no scene wiring is needed.
        private Image flashImage;
        private Coroutine flashRoutine;

        // Hitstop and slow motion are mutually exclusive; keep one handle each.
        private Coroutine hitStopRoutine;
        private Coroutine slowMotionRoutine;

        // Restore the selected view when a shake finishes.
        private Vector3 cameraBasePosition;
        private float shakeTimeLeft;
        private float shakeTotalTime;
        private float shakeCurrentAmplitude;

        private void Awake()
        {
            source = GetComponent<ISnapshotSource>();
            projectiles = GetComponent<ProjectileViewSystem>();
            if (audioDirector == null) audioDirector = GetComponent<AudioDirector>();

            if (targetCamera == null) targetCamera = Camera.main;
            if (targetCamera != null) cameraBasePosition = targetCamera.transform.position;

            CreateFlashOverlay();
        }

        private void Update()
        {
            // The snapshot source may be added after this component in the editor.
            if (source == null)
            {
                source = GetComponent<ISnapshotSource>();
                if (source == null) return;
            }

            // DrainEvents is the only path from Python events to visual feedback.
            foreach (SnapshotEvent gameplayEvent in source.DrainEvents())
            {
                HandleEvent(gameplayEvent);
            }
        }

        /// <summary>Dispatches one validated, deduplicated event.</summary>
        private void HandleEvent(SnapshotEvent gameplayEvent)
        {
            switch (gameplayEvent.Type)
            {
                case "hit":
                    HandleHit(gameplayEvent);
                    break;

                case "miss":
                    // Losing a heart must not feel rewarding: red flash only.
                    Flash(missFlashColor, 0.35f);
                    if (audioDirector != null) audioDirector.PlayMiss();
                    break;

                case "bomb_hit":
                    HandleBomb(gameplayEvent);
                    break;

                default:
                    Debug.LogWarning($"[AngryGroupmates] Unknown snapshot event type '{gameplayEvent.Type}'.");
                    break;
            }
        }

        /// <summary>Full hit timeline from the art guide.</summary>
        private void HandleHit(SnapshotEvent gameplayEvent)
        {
            // The projectile kind chooses both the feather colour and the SFX.
            string kind = projectiles != null ? projectiles.KindFor(gameplayEvent.TargetId) : null;

            // 0 ms: explosion, feathers, sound and score all start together.
            ExplosionBillboardFx.Spawn(explosionMaterial, gameplayEvent.WorldPosition, targetCamera);
            FeatherBurstFx.Spawn(FindFeatherPrefab(kind),
                gameplayEvent.WorldPosition, Random.Range(6, 11));
            FloatingScoreFx.Spawn("+" + gameplayEvent.Points, gameplayEvent.WorldPosition + Vector3.up * 0.2f,
                scoreColor, targetCamera);
            if (audioDirector != null) audioDirector.PlayHit(kind);

            // 60-90 ms: freeze, then shake.
            if (hitStopRoutine != null)
            {
                StopCoroutine(hitStopRoutine);
                Time.timeScale = 1f;
            }
            hitStopRoutine = StartCoroutine(HitStopThenShake());
        }

        /// <summary>Freezes time after a short delay, restores it, then shakes.</summary>
        private IEnumerator HitStopThenShake()
        {
            // WaitForSecondsRealtime is mandatory: WaitForSeconds would stall
            // once timeScale is zero.
            yield return new WaitForSecondsRealtime(hitStopDelay);

            float previousScale = Time.timeScale;
            Time.timeScale = 0f;
            yield return new WaitForSecondsRealtime(hitStopDuration);
            Time.timeScale = previousScale <= 0f ? 1f : previousScale;

            hitStopRoutine = null;

            // 90 ms: shake with the art guide's amplitude and decay.
            BeginShake(shakeAmplitude, shakeDuration);
        }

        /// <summary>TNT failure feel: white flash, explosion, slow motion, heavy shake.</summary>
        private void HandleBomb(SnapshotEvent gameplayEvent)
        {
            // A bomb ends the round; the hit freeze would fight the slow motion.
            if (hitStopRoutine != null)
            {
                StopCoroutine(hitStopRoutine);
                hitStopRoutine = null;
                Time.timeScale = 1f;
            }

            Flash(bombFlashColor, 0.5f);
            ExplosionBillboardFx.Spawn(explosionMaterial, gameplayEvent.WorldPosition, targetCamera, 0.35f);
            BeginShake(shakeAmplitude * 2f, 0.5f);
            if (audioDirector != null) audioDirector.PlayBomb();

            if (slowMotionRoutine != null)
            {
                StopCoroutine(slowMotionRoutine);
                Time.timeScale = 1f;
            }
            slowMotionRoutine = StartCoroutine(SlowMotion());
        }

        /// <summary>Temporarily slows scaled time, then restores normal speed.</summary>
        private IEnumerator SlowMotion()
        {
            Time.timeScale = bombSlowMotionScale;
            yield return new WaitForSecondsRealtime(bombSlowMotionDuration);
            Time.timeScale = 1f;
            slowMotionRoutine = null;
        }

        /// <summary>Starts (or restarts) a decaying camera shake.</summary>
        private void BeginShake(float amplitude, float duration)
        {
            if (targetCamera == null || TrackingCameraActive) return;
            shakeCurrentAmplitude = amplitude;
            shakeTotalTime = Mathf.Max(0.01f, duration);
            shakeTimeLeft = shakeTotalTime;
        }

        public void SetCameraBasePosition(Vector3 position)
        {
            cameraBasePosition = position;
        }

        /// <summary>Applies the shake offset after all other camera work.</summary>
        private void LateUpdate()
        {
            if (targetCamera == null) return;

            if (shakeTimeLeft > 0f)
            {
                // Unscaled time so the shake still decays during slow motion.
                shakeTimeLeft -= Time.unscaledDeltaTime;
                float weight = Mathf.Clamp01(shakeTimeLeft / shakeTotalTime);
                targetCamera.transform.position = cameraBasePosition
                    + Random.insideUnitSphere * (shakeCurrentAmplitude * weight);

                if (shakeTimeLeft <= 0f)
                {
                    targetCamera.transform.position = cameraBasePosition;
                }
            }
        }

        /// <summary>Picks the feather color that matches the hit projectile.</summary>
        private GameObject FindFeatherPrefab(string kind)
        {
            if (featherPrefabs == null || featherPrefabs.Length == 0) return null;

            if (!string.IsNullOrEmpty(kind))
            {
                foreach (KindPrefab entry in featherPrefabs)
                {
                    if (entry != null && entry.kind == kind && entry.prefab != null)
                    {
                        return entry.prefab;
                    }
                }
            }

            // Unknown kind (or target already despawned): use the first entry,
            // which the editor builder sets to the white feather.
            return featherPrefabs[0] != null ? featherPrefabs[0].prefab : null;
        }

        /// <summary>
        /// Builds a full-screen UI overlay for miss/bomb flashes. A single Image
        /// is enough; no canvas asset or prefab is required.
        /// </summary>
        private void CreateFlashOverlay()
        {
            // UI objects need RectTransforms from the start; adding Image to a
            // plain Transform would make rectTransform null and throw.
            GameObject canvasObject = new GameObject("Feedback Canvas", typeof(RectTransform));
            canvasObject.transform.SetParent(transform, false);

            Canvas canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            // Below the HUD (order 10) so the score/hearts stay readable through
            // flashes and the game-over panel is never washed out.
            canvas.sortingOrder = 5;

            CanvasScaler scaler = canvasObject.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);

            GameObject imageObject = new GameObject("Flash", typeof(RectTransform));
            imageObject.transform.SetParent(canvasObject.transform, false);

            flashImage = imageObject.AddComponent<Image>();
            flashImage.raycastTarget = false;
            flashImage.color = new Color(0f, 0f, 0f, 0f);
            flashImage.enabled = false;

            RectTransform rect = flashImage.rectTransform;
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
        }

        /// <summary>Runs a tint from the given color down to transparent.</summary>
        private void Flash(Color color, float duration)
        {
            if (flashImage == null) return;
            if (flashRoutine != null) StopCoroutine(flashRoutine);
            flashRoutine = StartCoroutine(FlashSequence(color, duration));
        }

        private IEnumerator FlashSequence(Color color, float duration)
        {
            flashImage.enabled = true;

            float elapsed = 0f;
            while (elapsed < duration)
            {
                // Unscaled time: the flash must finish even while hitstop/slow-mo
                // has scaled time near zero.
                elapsed += Time.unscaledDeltaTime;
                float alpha = color.a * (1f - Mathf.Clamp01(elapsed / duration));
                flashImage.color = new Color(color.r, color.g, color.b, alpha);
                yield return null;
            }

            flashImage.enabled = false;
            flashRoutine = null;
        }

        /// <summary>Always restore normal time when this component goes away.</summary>
        private void OnDestroy()
        {
            Time.timeScale = 1f;
        }
    }
}
