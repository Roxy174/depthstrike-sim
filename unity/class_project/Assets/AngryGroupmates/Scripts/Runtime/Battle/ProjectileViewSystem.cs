using System.Collections.Generic;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Renders the birds and TNT boxes described by snapshot projectiles.
    ///
    /// Centers and sizes follow the current snapshot in the same coordinates as scoring.
    /// </summary>
    public sealed class ProjectileViewSystem : MonoBehaviour
    {
        [Tooltip("Wire kind -> prefab. Assigned by the P4 scene builder.")]
        public KindPrefab[] prefabs;

        private ISnapshotSource source;
        private Camera sceneCamera;

        private GameObject warmupBird;
        private bool incomingMode;
        private Material trailMaterial;
        private StrikeGuideView strikeGuide;
        private readonly ProjectileSnapshot warmup = new ProjectileSnapshot { Kind = "red_bird", RadiusM = .042f, Alive = true };

        // One spawned view per wire projectile id.
        private readonly Dictionary<int, GameObject> views = new Dictionary<int, GameObject>();
        private readonly Dictionary<int, FlightSamples> flights = new Dictionary<int, FlightSamples>();

        // Last known kind per id, kept for the feedback system (feather color).
        private readonly Dictionary<int, string> kindById = new Dictionary<int, string>();

        // Ids seen in the current snapshot; anything else is despawned.
        private readonly HashSet<int> seenThisFrame = new HashSet<int>();

        // Scratch list because a dictionary cannot be modified while iterating.
        private readonly List<int> toRemove = new List<int>();

        // Prevents one warning per frame when a kind has no prefab configured.
        private readonly HashSet<string> warnedKinds = new HashSet<string>();

        /// <summary>Returns the last kind seen for an id, or null if unknown.</summary>
        public string KindFor(int id)
        {
            return kindById.TryGetValue(id, out string kind) ? kind : null;
        }

        private void Update()
        {
            // A hero can have both the live and recorded sources. Prefer the enabled
            // UDP receiver, even when it was added after the JSONL sample.
            if (source is not UdpSnapshotSource current || !current.isActiveAndEnabled)
            {
                if (TryGetComponent(out UdpSnapshotSource live) && live.isActiveAndEnabled)
                    source = live;
                else if (TryGetComponent(out JsonlSnapshotSource replay) && replay.isActiveAndEnabled)
                    source = replay;
                else
                    source = null;
            }
            if (source is UdpSnapshotSource receiver)
                receiver.TryGetPose(out _); // Projectiles can arrive without a valid skeleton.
            IReadOnlyList<ProjectileSnapshot> projectiles = source == null || (source is UdpSnapshotSource && source.Status != "live")
                ? System.Array.Empty<ProjectileSnapshot>()
                : source.Adapter.Projectiles;
            bool incoming = source?.Adapter.Intercept?.incoming_balls == true;
            if (incoming != incomingMode)
            {
                foreach (var previous in views.Values) if (previous != null) Destroy(previous);
                views.Clear();
                flights.Clear();
                if (warmupBird != null) Destroy(warmupBird);
                warmupBird = null;
                incomingMode = incoming;
            }
            UpdateWarmup(source as UdpSnapshotSource);
            seenThisFrame.Clear();
            bool showGuide = false;

            foreach (ProjectileSnapshot projectile in projectiles)
            {
                // Dead entries are not rendered; the removal pass below cleans up.
                if (!projectile.Alive) continue;

                seenThisFrame.Add(projectile.Id);
                kindById[projectile.Id] = projectile.Kind;

                if (!views.TryGetValue(projectile.Id, out GameObject view) || view == null)
                {
                    view = Spawn(projectile);
                    if (view == null) continue;
                    views[projectile.Id] = view;
                }

                var guide = source.Adapter.Intercept;
                if (guide?.strike_required == true && guide.status == "RUNNING" && projectile.Kind != "black_bird")
                {
                    if (!flights.TryGetValue(projectile.Id, out var flight))
                        flights.Add(projectile.Id, flight = new FlightSamples());
                    flight.Observe(source.Adapter.SampleSequence, source.Adapter.SampleTimeS,
                        source.Adapter.LastSnapshotAt, projectile.WorldPosition);
                    view.transform.position = flight.At(Time.unscaledTime);
                }
                else
                {
                    flights.Remove(projectile.Id);
                    view.transform.position = projectile.WorldPosition;
                }
                PresentBird(view.transform, projectile);
                var strike = guide?.strike_guide;
                if (guide?.status == "RUNNING" && strike?.target_id == projectile.Id &&
                    projectile.Kind != "black_bird" && StrikeGuideView.HasAim(strike) &&
                    source is UdpSnapshotSource liveSource && liveSource.poseCamera != null)
                {
                    if (strikeGuide == null)
                    {
                        var ground = GameObject.Find("Grass Ground");
                        float surface = ground != null && ground.TryGetComponent<Renderer>(out var groundMesh)
                            ? groundMesh.bounds.max.y : 0f;
                        strikeGuide = new StrikeGuideView(transform, surface);
                    }
                    strikeGuide.Apply(strike, liveSource.poseCamera, view.transform.position,
                        projectile.RadiusM, Time.unscaledTime, sceneCamera);
                    showGuide = true;
                }
            }
            if (!showGuide) strikeGuide?.Hide();

            // Despawn anything Python no longer reports as alive in this snapshot.
            toRemove.Clear();
            foreach (KeyValuePair<int, GameObject> pair in views)
            {
                if (pair.Value == null || !seenThisFrame.Contains(pair.Key))
                {
                    toRemove.Add(pair.Key);
                }
            }
            foreach (int id in toRemove)
            {
                if (views.TryGetValue(id, out GameObject view) && view != null)
                {
                    Destroy(view);
                }
                views.Remove(id);
                flights.Remove(id);
            }
        }

        // Interpolate the render transform on the source clock, using only positions
        // already emitted by scoring. Packet arrival jitter has no effect on this clock.
        public sealed class FlightSamples
        {
            // The recorded Astra round has a 79 ms p95 capture interval.
            // At 0.22 m/s this reserve is 17.6 mm along the flight.
            private const double BufferSeconds = .080;
            private readonly double[] times = new double[8];
            private readonly Vector3[] centers = new Vector3[8];
            private int newest, count, lastId;
            private double origin;
            private float receivedAtOrigin;

            public void Observe(int id, double sample, float receivedAt, Vector3 center)
            {
                if (count > 0 && id == lastId && sample == times[newest]) return;
                if (count == 0 || id <= lastId || sample <= times[newest] || sample - times[newest] > .18 ||
                    System.Math.Abs(sample - origin - (receivedAt - receivedAtOrigin)) > .18)
                {
                    count = 0;
                    origin = sample;
                    receivedAtOrigin = receivedAt;
                }
                newest = (newest + 1) % times.Length;
                times[newest] = sample;
                centers[newest] = center;
                count = Mathf.Min(count + 1, times.Length);
                lastId = id;
            }

            public Vector3 At(float now)
            {
                double sample = origin + (now - receivedAtOrigin) - BufferSeconds;
                int right = newest;
                if (sample >= times[right]) return centers[right];
                for (int n = 1; n < count; n++)
                {
                    int left = (right + times.Length - 1) % times.Length;
                    if (sample >= times[left])
                        return Vector3.Lerp(centers[left], centers[right],
                            (float)((sample - times[left]) / (times[right] - times[left])));
                    right = left;
                }
                return centers[right];
            }
        }

        private void UpdateWarmup(UdpSnapshotSource live)
        {
            var guide = live != null && live.Status == "live" ? live.Adapter.Intercept : null;
            var markers = guide?.practice?.markers;
            bool visible = guide?.status == "CALIBRATING" && live.poseCamera != null && markers != null &&
                markers.Length > 0 && markers[0]?.name == "warmup" && SnapshotProtocol.IsVector3(markers[0].position);
            if (visible)
            {
                warmup.WorldPosition = SnapshotProtocol.ToWorld(markers[0].position, live.poseCamera);
                if (warmupBird == null) warmupBird = Spawn(warmup);
                if (warmupBird != null)
                {
                    warmupBird.transform.position = warmup.WorldPosition;
                    PresentBird(warmupBird.transform, warmup);
                }
            }
            if (warmupBird != null && warmupBird.activeSelf != visible) warmupBird.SetActive(visible);
        }

        /// <summary>Instantiates the configured prefab for one projectile.</summary>
        private GameObject Spawn(ProjectileSnapshot projectile)
        {
            GameObject prefab = FindPrefab(projectile.Kind);
            if (prefab == null)
            {
                if (warnedKinds.Add(projectile.Kind ?? "(null)"))
                {
                    Debug.LogWarning($"[AngryGroupmates] No prefab configured for projectile kind '{projectile.Kind}'.");
                }
                return null;
            }

            // The prefab root already sits at the documented pivot; only the
            // transform is driven afterwards.
            GameObject view = Instantiate(prefab, projectile.WorldPosition, Quaternion.identity);
            view.name = $"{projectile.Kind} #{projectile.Id}";
            if (incomingMode && projectile != warmup && projectile.Kind != "black_bird")
                AddFlightTrail(view, projectile);
            PresentBird(view.transform, projectile);
            return view;
        }

        private void PresentBird(Transform visual, ProjectileSnapshot projectile)
        {
            // Body half-widths measured from the four art meshes in model space.
            float modelRadius = projectile.Kind switch
            {
                "red_bird" => .176f,
                "yellow_bird" => .170f,
                "blue_bird" => .120f,
                "black_bird" => .193f,
                _ => 0f,
            };
            if (modelRadius <= 0f) return;
            if (projectile.RadiusM > 0f)
                visual.localScale = Vector3.one * (projectile.RadiusM / modelRadius);
            if (sceneCamera == null) sceneCamera = Camera.main;
            if (sceneCamera == null) return;
            Vector3 facing = sceneCamera.transform.position - visual.position;
            if (!incomingMode || projectile.Kind == "black_bird") facing.y = 0f;
            if (facing.sqrMagnitude > 1e-6f)
                visual.rotation = Quaternion.LookRotation(facing, Vector3.up);
        }

        private void AddFlightTrail(GameObject bird, ProjectileSnapshot projectile)
        {
            if (trailMaterial == null) trailMaterial = new Material(Shader.Find("Sprites/Default"));
            Color color = projectile.Kind == "blue_bird" ? new Color(.16f, .63f, 1f) :
                projectile.Kind == "yellow_bird" ? new Color(1f, .65f, .10f) : new Color(.97f, .27f, .21f);
            var trail = bird.AddComponent<TrailRenderer>();
            trail.sharedMaterial = trailMaterial;
            trail.time = .18f;
            trail.minVertexDistance = .003f;
            trail.startWidth = projectile.RadiusM * .40f;
            trail.endWidth = 0f;
            trail.startColor = new Color(color.r, color.g, color.b, .75f);
            trail.endColor = new Color(color.r, color.g, color.b, 0f);
        }

        private void OnDestroy()
        {
            strikeGuide?.Dispose();
            if (trailMaterial != null) Destroy(trailMaterial);
            if (warmupBird != null) Destroy(warmupBird);
            foreach (var view in views.Values) if (view != null) Destroy(view);
        }

        /// <summary>Looks up the prefab for a wire kind.</summary>
        private GameObject FindPrefab(string kind)
        {
            if (prefabs == null || string.IsNullOrEmpty(kind)) return null;
            foreach (KindPrefab entry in prefabs)
            {
                if (entry != null && entry.kind == kind) return entry.prefab;
            }
            return null;
        }
    }
}
